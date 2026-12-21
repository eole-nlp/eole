#!/usr/bin/env bash
set -euo pipefail

# The old trainer produced .pt files and cannot reproduce the current fixtures.
echo "Fixture rebuild disabled. Use the checked-in safetensors directories under tests/ (test_model, test_model2, test_model_lm)." >&2
exit 1
