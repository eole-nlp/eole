#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python="${TEST_PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="" EOLE_REQUIRE_GPU_TESTS=0 EOLE_REQUIRE_DISTRIBUTED_TESTS=0

echo "Checking formatting with Black"
git ls-files -z -- '*.py' | xargs -0 "$python" -m black --check

echo "Checking lint with flake8"
git ls-files -z -- '*.py' | xargs -0 "$python" -m flake8

echo "Running CPU tests and validating recipe configurations"
"$python" -m pytest --strict-markers tests
