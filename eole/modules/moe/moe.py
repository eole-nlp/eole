"""MoE mixture of experts"."""

import torch
import torch.nn as nn
from eole.modules.mlp.transformer_mlp import MLP
from torch.distributed import all_reduce

from eole.modules.moe.expert_execution import ResidentExpertExecutor

# Expert execution backends (ResidentExpertExecutor, naive_moe, vectorized_moe,
# GroupedExperts and the EXPERT_EXECUTORS registry) live in eole.modules.moe.expert_execution.

__all__ = ["MoE"]


class MoE(nn.Module):
    def __init__(
        self,
        model_config,
        running_config,
        *,
        expert_format=None,
    ):
        super().__init__()
        self.block_float = expert_format is not None
        if self.block_float:
            from eole.modules.moe.block_float_experts import BlockFloatExperts

            self.gate = nn.Linear(model_config.hidden_size, model_config.num_experts, bias=False)
            self.gate.preserve_checkpoint_dtype = True
            self.register_buffer("score_correction", torch.empty(model_config.num_experts))
            self.preserve_checkpoint_dtype = True
            self.experts = BlockFloatExperts(model_config, expert_format)
            self.num_experts_per_tok = model_config.num_experts_per_tok
            self.route_scale = model_config.layer_loop.route_scale
            # Block-float experts have no shared expert; keep the attributes the
            # shared setup path reads defined so the two variants stay compatible.
            self.shared_experts = None
            self.shared_expert_gate = None
            self.parallel_gpu = running_config.parallel_gpu
            self.moe_softmax_after = model_config.moe_softmax_after
            self.moe_renormalize = model_config.moe_renormalize
            self._gates_fused = False
            self.activation_function = "silu"
            self._executor = None
            self._weight_only_experts = None
            self._shared_gemv = None
            return
        self.experts = nn.ModuleList(
            [
                MLP(
                    model_config,
                    running_config,
                    moe_transformer_ff=model_config.moe_transformer_ff,
                )
                for i in range(model_config.num_experts)
            ]
        )
        self.gate = nn.Linear(model_config.hidden_size, model_config.num_experts, bias=False)
        self.num_experts_per_tok = model_config.num_experts_per_tok
        self.parallel_gpu = running_config.parallel_gpu
        if model_config.num_shared_experts > 0:
            self.shared_experts = MLP(
                model_config,
                running_config=running_config,
                moe_transformer_ff=model_config.moe_transformer_ff * model_config.num_shared_experts,
            )
            if model_config.shared_expert_gate:
                self.shared_expert_gate = nn.Linear(model_config.hidden_size, 1, bias=False)
            else:
                self.shared_expert_gate = None
        else:
            self.shared_experts = None
            self.shared_expert_gate = None
        self.moe_softmax_after = model_config.moe_softmax_after
        self.moe_renormalize = model_config.moe_renormalize
        self._gates_fused = False

        self.activation_function = next(
            (a for a in ("gelu", "relu", "silu") if a in model_config.mlp_activation_fn), None
        )

        self._executor = ResidentExpertExecutor(self.experts, self.activation_function)
        self._weight_only_experts = None
        self._shared_gemv = None

    def _maybe_fuse_gates(self):
        """Fuse all expert gates, executed only once."""
        if self._gates_fused:
            return

        for expert in self.experts:
            if hasattr(expert, "_fuse_gate") and getattr(expert, "up_proj", None) is not None:
                expert._fuse_gate()

        if self.shared_experts is not None and getattr(self.shared_experts, "up_proj", None) is not None:
            self.shared_experts._fuse_gate()

        self._gates_fused = True

    def _maybe_init_quant_weights(self, device, dtype):
        self._executor._maybe_init_quant_weights(device, dtype)

    def forward(self, x, *, fast_decode=False):
        if self.block_float:
            flat = x.reshape(-1, x.size(-1))
            if getattr(self.experts, "native_fp4", False):
                from eole.triton.nvfp4_moe import native_experts

                from eole.triton.looped_decode import fused_route_batch

                weights, indices = fused_route_batch(
                    flat, self.gate.weight, self.score_correction, self.num_experts_per_tok, self.route_scale
                )
                return native_experts(self.experts, flat, weights, indices).view_as(x)
            if fast_decode and flat.size(0) <= 8 and getattr(self, "decode_experts", None) is not None:
                # Short verification blocks (up to 8 tokens) are faster through
                # the per-token fused route + expert kernels than through the
                # grouped prefill GEMM: measured 204us vs 331us at M=4.
                if flat.size(0) == 1:
                    return self.decode_experts(self, flat).view_as(x)
                return torch.cat(
                    [self.decode_experts(self, flat[m : m + 1]) for m in range(flat.size(0))], dim=0
                ).view_as(x)
            weights, indices = self.route(flat)
            return self.experts(flat, weights, indices, fast_decode=fast_decode).view_as(x)

        if self.training:
            self._maybe_fuse_gates()
        else:
            self._maybe_init_quant_weights(x.device, x.dtype)

        B, T, C = x.shape

        # flatten only token dimension, but keep track
        x_flat = x.view(-1, C)

        shared_gate_logits = None
        if getattr(self, "_router_fused", False) and not self.training and not torch.is_grad_enabled():
            num_experts = self.gate.out_features
            if x_flat.is_cuda:
                from eole.triton.bf16_gemv import linear as decode_linear
            else:
                decode_linear = torch.nn.functional.linear
            router_out = decode_linear(x_flat, self._router_weight)
            if (
                self.parallel_gpu == 1
                and not torch.is_grad_enabled()
                and not self.moe_softmax_after
                and x_flat.size(0) == 1
                and not torch.compiler.is_compiling()
                and x_flat.is_cuda
            ):
                from eole.triton.router_topk import router_topk

                expert_weights, expert_indices = router_topk(
                    router_out[..., :num_experts], self.num_experts_per_tok, renormalize=self.moe_renormalize
                )
            else:
                expert_weights, expert_indices = self._route_scores(router_out[..., :num_experts])
            shared_gate_logits = router_out[..., num_experts:]
        else:
            expert_weights, expert_indices = self.route(x_flat)
        packed = self._weight_only_experts
        tokens = x_flat.size(0)
        shared_out = None
        if (
            packed is not None
            and not self.training
            and not torch.is_grad_enabled()
            and packed.supports_token_count(tokens, self.num_experts_per_tok)
        ):
            if tokens > 1 and packed.prefill_w4a4:
                y = packed.w4a4(x_flat, expert_weights, expert_indices)
            else:
                y = packed(x_flat, expert_weights, expert_indices)
            if tokens == 1 and self._shared_gemv is not None and self.shared_experts is not None:
                shared_out = self._shared_forward(x_flat)
        else:
            y = self._executor.execute(x_flat, expert_weights, expert_indices, training=self.training)
        return self.combine(x, y.view(B, T, C), shared_gate_logits, shared_out=shared_out)

    def _shared_forward(self, x_flat):
        """Decode fast path for the (unquantized) shared expert via triton GEMVs."""
        import torch.nn.functional as F

        from eole.triton.bf16_gemv import bf16_gemv

        w_gate_up, w_down = self._shared_gemv
        ff = w_gate_up.shape[0] // 2
        gate_up = bf16_gemv(x_flat, w_gate_up)
        hidden = F.silu(gate_up[:, :ff]) * gate_up[:, ff:]
        return bf16_gemv(hidden.contiguous(), w_down)

    def _fuse_router_shared_gate(self):
        """Fold the 1-logit shared-expert gate into the router (one GEMM)."""
        if self.shared_expert_gate is None or getattr(self, "_router_fused", False):
            return
        if type(self.gate) is not nn.Linear or type(self.shared_expert_gate) is not nn.Linear:
            return
        if self.gate.bias is not None or self.shared_expert_gate.bias is not None:
            return
        with torch.no_grad():
            self._router_weight = nn.Parameter(torch.cat([self.gate.weight, self.shared_expert_gate.weight], dim=0))
        self._router_fused = True

    def _route_scores(self, scores):
        K = self.num_experts_per_tok
        if self.parallel_gpu > 1:
            all_reduce(scores)
        if not self.moe_softmax_after:
            scores = scores.softmax(dim=-1)
        expert_weights, expert_indices = torch.topk(scores, K, dim=-1, sorted=False)
        if self.moe_softmax_after:
            expert_weights = expert_weights.softmax(dim=-1)
        elif self.moe_renormalize:
            expert_weights = expert_weights / expert_weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        return expert_weights, expert_indices

    def route(self, x_flat):
        """GPU routing shared by resident and hybrid execution."""
        if self.block_float:
            # Looped block-float experts route on sigmoid scores with the
            # checkpoint's correction bias, not on the softmax router.
            scores = torch.nn.functional.linear(x_flat.float(), self.gate.weight.float()).sigmoid()
            indices = (scores + self.score_correction).topk(self.num_experts_per_tok, sorted=False).indices
            weights = scores.gather(-1, indices)
            return weights * (self.route_scale / (weights.sum(dim=-1, keepdim=True) + 1e-20)), indices
        # ── Gate ──────────────────────────────────────────────────────────────
        scores = self.gate(x_flat)  # (BT, num_experts)
        return self._route_scores(scores)

    def combine(self, x, y, shared_gate_logits=None, shared_out=None):
        """Combine routed results with the optional shared expert."""
        B, T, _ = x.shape
        # ── Optional shared experts ───────────────────────────────────────────
        if self.shared_experts is not None:
            if shared_out is None:
                shared_out = self.shared_experts(x)
            else:
                shared_out = shared_out.view(B, T, -1)
            if self.shared_expert_gate is not None:
                if shared_gate_logits is None:
                    x_flat_for_gate = x.view(-1, x.shape[-1])
                    shared_gate_logits = self.shared_expert_gate(x_flat_for_gate)
                if (
                    y.is_cuda
                    and not torch.is_grad_enabled()
                    and y.numel() == y.size(-1)
                    and y.dtype == shared_out.dtype
                    and y.is_contiguous()
                    and shared_out.is_contiguous()
                    and shared_gate_logits.numel() == 1
                ):
                    from eole.triton.router_topk import add_sigmoid_gate

                    return add_sigmoid_gate(y, shared_out.reshape(-1), shared_gate_logits.reshape(-1)).view_as(y)
                gate_val = torch.sigmoid(shared_gate_logits).view(B, T, 1)
                y = y + gate_val * shared_out
            else:
                y = y + shared_out

        return y
