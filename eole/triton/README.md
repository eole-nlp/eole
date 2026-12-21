# Triton kernel parity matrix

[The parity suite](../../tests/test_triton_kernel_parity.py) exercises a public
entry point in every Triton implementation module. Inputs sweep signed values
from −24 to 24 and are scaled where appropriate for the operation. Separate
cases cover byte layouts, invalid indices, saturation, masked positions, tail
tiles, and rounding boundaries. All comparisons use `rtol=0`. Use exact
comparisons for discrete outputs and bit-exact paths, and an explicit absolute
budget for differences from reduction order or low-precision rounding.

| Module | Direct sweep and reference | Additional coverage |
| --- | --- | --- |
| `bf16_gemv` | Odd-width BF16 GEMV against PyTorch linear | [Fused residual projections](../../tests/test_fused_gated_residual.py) |
| `block_float_moe` | Routed MXFP8 expert GEMV against dequantized weights | [Inkling expert execution](../../tests/test_inkling2.py) |
| `dflash2` | BF16 normalization and split-half rotation with explicit rounding | [Drafter cache and graph replay](../../tests/test_dflash2.py) |
| `fp8_kv` | FP8 cache append against clamped PyTorch conversion, exact byte codes and invalid-row preservation | [Cache reuse and replay](../../tests/test_fp8_kv.py) |
| `fused_moe` | Routed gate, activation, down projection and weighted reduction against dense expert math | [Expert execution](../../tests/test_expert_execution.py) |
| `fused_moe_int4` | GPTQ and AWQ packing, group scales and zero points, FP32 and BF16, reused output buffer against unpacked expert math | [Quantized expert placement](../../tests/test_cached_experts.py) |
| `gdn_ab` | One through four packed projection rows against PyTorch linear | [A/B pairing and saved verifier](../../tests/test_gdn_ab_kernel.py) |
| `gdn_fused` | Bit-exact decay and beta across the softplus and sigmoid bands | [Parameter replacement and gated RMSNorm](../../tests/test_qsa_and_gdn_fusions.py) |
| `gdn_verify` | BF16 cache rounding after each token against a scalar recurrence | [Single-step FLA reference and graph compilation](../../tests/test_gated_delta_net_speculation.py) |
| `host_gather` | Byte-exact gather from three pinned host shards with repeats, boundaries, and invalid rows | [Mapped lookup caller](../modules/ngram_embedding.py) |
| `index_select` | Masked, tail-tile group selection against PyTorch scores and sort | [Indexed decoder](../../tests/test_convert_indexed_decoder.py) |
| `looped_decode` | Batched sigmoid routing against PyTorch projection, top-k and normalization | [Inkling decode kernels](../../tests/test_inkling2.py) |
| `looped_decoder` | Interleaved SiTU activation against PyTorch tanh and sigmoid | [Looped graph and attention](../../tests/test_inkling2.py) |
| `moe_fuse` | SiLU gate multiplication and weighted reduction against PyTorch | [Expert execution](../../tests/test_expert_execution.py) |
| `nvfp4_expert_gemv` | Packed FP4 weights against an independent E2M1 lookup and dense projection, SM12x | [Shared and per-route inputs](../../tests/test_nvfp4_expert_gemv.py) |
| `nvfp4_moe` | Native FP4 row quantization against E2M1 reference codes and scales, including a zero row, SM12x | [W4A4 projection and graph replay](../../tests/test_native_fp4_moe.py) |
| `qsa_decode` | Grouped masked attention across the split boundary against PyTorch softmax and matmul | [Head-count and mask checks](../../tests/test_qsa_and_gdn_fusions.py) |
| `relative_attention` | Clipped keys and normalized values written across ring wrap against PyTorch | [Relative decode with sink and gate](../../tests/test_inkling2.py) |
| `residual` | Scaled SiLU and sigmoid against PyTorch across a partial final tile | [Grouped norm and residual injection](../../tests/test_fused_gated_residual.py) |
| `router_topk` | Single-row scores against PyTorch softmax, top-k and renormalization | [Routing and shared sigmoid gate](../../tests/test_router_fusions.py) |

The [GPU workflow](../../.github/workflows/continuous_gpu.yml) collects
`tests/test_*.py`. On that runner `EOLE_REQUIRE_GPU_TESTS=1` checks CUDA and
required libraries before collection and fails tests that skip because a
required GPU prerequisite is missing. Architecture-specific tests still
report skips when the runner lacks the hardware they target. Run the
entire matrix on an SM12x device to exercise both NVFP4 entries.

```bash
EOLE_REQUIRE_GPU_TESTS=1 EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 \
  TRITON_DEFAULT_FP_FUSION=1 python -m pytest -q -rs tests/test_triton_kernel_parity.py
```
