"""Eole-native decode kernels for the Inkling 2 Mini looped decoder.

Replaces the former external vLLM SM120 adapter: expert routing, expert
projections and dense decode projections all run on kernels that live in
``eole.triton.inkling_decode``. Attached by
``TransformerDecoder.prepare_looped_inference`` on Hopper/Blackwell.
"""

import torch
from torch import nn
from torch.nn import functional as F


class EoleDecodeKernels:
    """Dense BF16 projections for single-token decode via the eole ll_gemm."""

    def linear(self, x, weight, out_dtype=None):
        return self.sm12x_bf16_ll_gemm(x, weight, out_dtype=out_dtype)

    def sm12x_bf16_ll_gemm(self, x, weight, out_dtype=None):
        if weight.dim() == 3:
            out = torch.bmm(x, weight.transpose(1, 2))
        elif (
            weight.size(0) >= 2048
            and x.size(-1) >= 512
            and x.reshape(-1, x.size(-1)).size(0) <= 16
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
        ):
            from eole.triton.inkling_decode import ll_gemm

            return ll_gemm(x, weight, out_dtype=out_dtype)
        else:
            out = F.linear(x, weight)
        return out if out_dtype is None else out.to(out_dtype)

    @property
    def dense(self):
        return self

    def projections(self, attention, q, k, v):
        weight = attention.input_weight
        if q is k and q is v:
            output = self.linear(q, weight)
        else:
            rows = attention.query_rows
            kv = attention.projection_sizes[-2]
            parts = [
                self.linear(q, weight[:rows]),
                self.linear(k, weight[rows : rows + kv]),
                self.linear(v, weight[rows + kv :]),
            ]
            output = torch.cat(parts, dim=-1)
        return output.split(attention.projection_sizes, dim=-1)


class RoutedEoleExperts(nn.Module):
    """Fused route + block-float expert projections for one decode token."""

    def __init__(self, moe):
        super().__init__()
        self.num_experts_per_tok = moe.num_experts_per_tok
        self.route_scale = moe.route_scale
        self.register_buffer("router", moe.gate.weight)
        self.register_buffer("correction", moe.score_correction.float())

    def forward(self, moe, x):
        from eole.triton.inkling_decode import expert_down, expert_gate_up, fused_route
        from eole.triton.looped_decoder import sum_routes

        weights, indices = fused_route(x, self.router, self.correction, self.num_experts_per_tok, self.route_scale)
        experts = moe.experts
        activated = expert_gate_up(x, indices, experts.gate_up, experts.gate_softcap, experts.up_softcap)
        routes = expert_down(activated, indices, experts.down)
        return sum_routes(routes, weights, x.shape)
