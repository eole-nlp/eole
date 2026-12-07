"""Learned mixing and injection across parallel residual streams."""

import torch
from torch import nn
from torch.nn import functional as F


class GroupedResidualNorm(nn.Module):
    def __init__(self, hidden_size, streams, eps):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size * streams))

    def forward(self, x):
        groups = x.float().unflatten(-1, (-1, self.hidden_size))
        normed = groups * torch.rsqrt(groups.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normed.flatten(-2) * (1.0 + self.weight.float())).to(x.dtype)


class GatedResidual(nn.Module):
    def __init__(self, hidden_size, config, eps, *, inject=True):
        super().__init__()
        self.streams = config.streams
        self.fused_decode = False
        self.rank = config.rank
        width = self.streams * hidden_size
        self.norm = GroupedResidualNorm(hidden_size, self.streams, eps)
        self.mix_down = nn.Linear(width, config.rank, bias=False)
        self.mix_up = nn.Linear(config.rank, width, bias=False)
        self.inject = nn.Linear(width, self.streams, bias=False) if inject else None

    def fuse_inject(self):
        """Fold the tiny inject projection into mix_down (one GEMM per call)."""
        if self.inject is None or getattr(self, "_inject_fused", False):
            return
        if type(self.mix_down) is not nn.Linear or type(self.inject) is not nn.Linear:
            return
        if self.mix_down.bias is not None or self.inject.bias is not None:
            return
        with torch.no_grad():
            # A buffer, not a Parameter: mix_down and inject stay registered for
            # the unfused path, and the folded copy must not reach state_dict().
            self.register_buffer(
                "_mix_inject_weight", torch.cat([self.mix_down.weight, self.inject.weight], dim=0), persistent=False
            )
        self._inject_fused = True

    def _mix_gate(self, normed):
        """Return (mix_down output, inject output) from one or two GEMMs."""
        if getattr(self, "_inject_fused", False) and not self.training and not torch.is_grad_enabled():
            if normed.is_cuda:
                from eole.triton.bf16_gemv import linear as decode_linear
            else:
                decode_linear = F.linear
            out = decode_linear(normed, self._mix_inject_weight)
            return out[..., : self.rank], out[..., self.rank :]
        gate = self.mix_down(normed)
        inject = self.inject(normed) if self.inject is not None else None
        return gate, inject

    def _can_fuse(self, x):
        return (
            self.fused_decode
            and not self.training
            and not torch.is_grad_enabled()
            and x.is_cuda
            and torch.version.cuda is not None
            and x.is_contiguous()
            and x.numel() == x.size(-1)
            and x.dtype in (torch.float16, torch.bfloat16)
        )

    def _decode_gates(self, normed):
        """Return the rank gate and the stream injection gate for one row."""
        from eole.triton import residual

        weight = getattr(self, "_mix_inject_weight", None)
        if weight is not None:
            from eole.triton.bf16_gemv import MIN_GEMV_WEIGHT_ELEMENTS, bf16_gemv

            if (
                weight.dtype == normed.dtype == torch.bfloat16
                and weight.is_contiguous()
                and weight.numel() >= MIN_GEMV_WEIGHT_ELEMENTS
                and not torch.compiler.is_compiling()
            ):
                # One GEMV with the silu/sigmoid epilogue fused in.
                projected = bf16_gemv(normed.reshape(1, -1), weight, mix_rank=self.rank, inv_streams=1.0 / self.streams)
                return projected.view(*normed.shape[:-1], -1).split((self.rank, self.streams), dim=-1)

        gate, injection = self._mix_gate(normed)
        gate = residual.silu_scaled(gate, 1.0 / self.streams)
        if injection is not None:
            injection = residual.sigmoid_scaled(injection, 1.0 / self.streams, 2.0)
        return gate, injection

    def _forward_normed(self, normed):
        from eole.triton import residual

        gate, injection = self._decode_gates(normed)
        mixed = residual.mix(normed, self.mix_up(gate), self.streams)
        return mixed if injection is None else (mixed, injection)

    def _can_fuse_update(self, x, update, weights, hidden_size):
        """True when a residual update can take the fused Triton add."""
        return (
            self._can_fuse(x)
            and update.shape == (*x.shape[:-1], hidden_size)
            and weights.shape == (*x.shape[:-1], self.streams)
            and update.device == weights.device == x.device
            and update.dtype == weights.dtype == x.dtype
            and update.is_contiguous()
            and weights.is_contiguous()
        )

    def norm_add(self, x, update, weights, norm):
        """Fused residual add + the following grouped norm (decode only).

        Returns (raw_add, normed) so the caller can keep the unnormed residual
        for the layer's final add while saving one kernel per layer.
        """
        if self._can_fuse_update(x, update, weights, norm.hidden_size):
            from eole.triton import residual

            add_out = torch.empty_like(x)
            normed = residual.grouped_norm_add(
                x, update, weights, norm.weight, norm.hidden_size, norm.eps, out_add=add_out
            )
            return add_out, normed
        add_out = self.add(x, update, weights)
        return add_out, norm(add_out)

    def forward(self, x):
        if self._can_fuse(x):
            from eole.triton import residual

            normed = residual.grouped_norm(x, self.norm.weight, self.norm.hidden_size, self.norm.eps)
            return self._forward_normed(normed)
        else:
            normed = self.norm(x)
            gate_pre, inject_pre = self._mix_gate(normed)
            gate = self.mix_up(F.silu(gate_pre / self.streams)).sigmoid()
            mixed = (gate * normed).unflatten(-1, (self.streams, -1)).mean(dim=-2)
            injection = None if inject_pre is None else 2 * torch.sigmoid(inject_pre / self.streams)
        return mixed if injection is None else (mixed, injection)

    def add(self, x, update, weights):
        if self._can_fuse_update(x, update, weights, self.norm.hidden_size):
            from eole.triton import residual

            return residual.add(x, update, weights)
        return x + (weights.unsqueeze(-1) * update.unsqueeze(-2)).flatten(-2)
