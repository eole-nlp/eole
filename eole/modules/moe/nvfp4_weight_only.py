"""Group packed routed expert weights without changing the saved checkpoint."""

import torch
from torch.nn import functional as F

from eole.modules.quant.compressed_float_linear import CompressedFloatLinear


class NVFP4WeightOnlyExperts:
    def __init__(self, experts, *, prefill_max_tokens=0, prefill_w4a4=False):
        self.prefill_max_tokens = prefill_max_tokens
        self.prefill_w4a4 = prefill_w4a4
        self.banks = []
        self._gate_up_split = 0
        # gate_up_proj and up_proj share the same input: fuse them into one GEMV
        # bank (one kernel launch per layer instead of two).
        first = experts[0]
        if getattr(first, "up_proj", None) is not None and getattr(first, "gate_up_proj", None) is not None:
            names = ("gate_up_proj", "up_proj")
            self._gate_up_split = first.gate_up_proj.qweight.shape[0]
        else:
            names = ("gate_up_proj",)
        groups = [names, ("down_proj",)]
        for group_names in groups:
            projections_per_expert = [[getattr(expert, name) for name in group_names] for expert in experts]
            weight = torch.stack([torch.cat([p.qweight for p in row], dim=0) for row in projections_per_expert])
            scales = torch.stack(
                [torch.cat([p.scales.view(torch.uint8) for p in row], dim=0) for row in projections_per_expert]
            ).view(torch.float8_e4m3fn)
            # Per-output-row global scales so a fused bank keeps each part's scale.
            outer = torch.stack(
                [
                    torch.cat(
                        [p.weight_global_scale.reshape(()).float().reciprocal().expand(p.qweight.shape[0]) for p in row]
                    )
                    for row in projections_per_expert
                ]
            )
            for index, row in enumerate(projections_per_expert):
                # Share storage with the original modules, including for large-prefill fallback.
                offset = 0
                for p in row:
                    rows = p.qweight.shape[0]
                    p.qweight = weight[index][offset : offset + rows]
                    p.scales = scales[index][offset : offset + p.scales.shape[0]]
                    offset += rows
            self.banks.append((weight, scales, outer))

    @classmethod
    def supports(cls, experts):
        for expert in experts:
            for name in ("gate_up_proj", "up_proj", "down_proj"):
                p = getattr(expert, name, None)
                if (
                    not isinstance(p, CompressedFloatLinear)
                    or p.bias is not None
                    or p.qweight.device.type != "cuda"
                    or p.qweight.dtype != torch.uint8
                    or not p.is_fp4
                ):
                    return False
        return bool(experts)

    def supports_token_count(self, tokens, experts_per_token):
        # Admission is also bounded by routes, which size both intermediates.
        max_tokens, max_routes = (1024, 8192) if self.prefill_w4a4 else (128, 1024)
        return tokens == 1 or (
            1 < tokens <= min(self.prefill_max_tokens, max_tokens) and tokens * experts_per_token <= max_routes
        )

    def _activate(self, gate_up):
        if not self._gate_up_split:
            return F.silu(gate_up)
        from eole.triton.moe_fuse import silu_mul

        gate, up = gate_up.split((self._gate_up_split, gate_up.shape[-1] - self._gate_up_split), dim=-1)
        return silu_mul(gate, up)

    def w4a4(self, inputs, weights, ids):
        """Experimental grouped tensor-core prefill using the existing native FP4 operator."""
        from eole.modules.moe.moe_quant_utils import _moe_align_block_size
        from eole.triton.nvfp4_moe import project_bank

        top_k = ids.size(1)
        routing = _moe_align_block_size(ids, 32, self.banks[0][0].size(0))
        gate_up = project_bank(inputs, self.banks[0], routing, top_k=top_k, shared_input=True)
        down = project_bank(self._activate(gate_up), self.banks[1], routing, top_k=top_k, shared_input=False)
        return (down.view(*ids.shape, -1) * weights.unsqueeze(-1)).sum(dim=1)

    def __call__(self, inputs, weights, ids):
        from eole.triton.moe_fuse import weighted_sum
        from eole.triton.nvfp4_expert_gemv import project

        gate_up = project(inputs, self.banks[0], ids, shared=True)
        down = project(self._activate(gate_up), self.banks[1], ids, shared=False)
        if inputs.size(0) == 1:
            return weighted_sum(down, weights.reshape(-1)).view(1, -1)
        routed = down.view(*ids.shape, -1)
        return (routed * weights.unsqueeze(-1)).sum(dim=1)
