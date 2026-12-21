#!/usr/bin/env bash
# Explicit nodes make a deleted or renamed regression a collection error.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export EOLE_REQUIRE_DISTRIBUTED_TESTS=1 EOLE_TORCH_COMPILE=0
exec timeout --kill-after=30s 14m "${TEST_PYTHON:-python3}" -m pytest --strict-markers -v -rs --durations=10 \
    tests/test_training_launch.py::test_distributed_training_resume \
    tests/test_training_launch.py::test_distributed_training_failure \
    tests/test_parallel_inference.py::test_two_gpu_inference \
    tests/test_parallel_translation.py::test_two_gpu_translation \
    tests/test_decoder_graph_tensor_parallel.py::TestTensorParallelDecoderGraph \
    tests/test_quantized_tensor_parallel.py::TestPackedTensorParallel::test_two_gpu_marlin_outputs_match_full_projection
