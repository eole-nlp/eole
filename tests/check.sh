#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "Checking formatting with Black"
python -m black --check .

echo "Checking lint with flake8"
python -m pflake8 --extend-exclude=.venv .

echo "Running the CPU pytest suite"
CUDA_VISIBLE_DEVICES="" python -m pytest tests --ignore=tests/test_recipes.py

echo "Validating recipe configurations"
CUDA_VISIBLE_DEVICES="" python tests/test_recipes.py recipes
