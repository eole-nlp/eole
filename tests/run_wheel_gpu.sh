#!/usr/bin/env bash
# Run from the repository root with one local CUDA wheel.
set -euo pipefail
[[ $# == 1 && -f $1 ]] || { echo "Expected one CUDA wheel" >&2; exit 2; }
wheel=$(realpath "$1")
tmp=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/eole-wheel.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
unset PYTHONPATH
export PYTHONNOUSERSITE=1
torch_version=${TORCH_VERSION:-2.15.0}
cuda_version=${CUDA_VERSION:-13.2.1}
cuda=${cuda_version%.*}
echo "### $(basename "$wheel")"
"${GPU_PYTHON:-python3}" -m venv "$tmp/env"
python="$tmp/env/bin/python"
"$python" -m pip install -q --index-url "https://download.pytorch.org/whl/cu${cuda//./}" "torch==$torch_version"
"$python" -m pip install -q "${wheel}[train,fla]" pytest pytest-timeout
mkdir -p "$tmp/tests" "$tmp/recipes/fineweb-edu-and-more"
touch "$tmp/tests/__init__.py"
cp tests/{test_marlin_launch,test_gated_delta_net_dispatch,test_post_training_gate,recovery_utils}.py "$tmp/tests/"
cp recipes/fineweb-edu-and-more/sft.yaml "$tmp/recipes/fineweb-edu-and-more/"
cp pyproject.toml "$tmp/"
cd "$tmp"
"$python" -m pip check
"$python" - "$torch_version" "$cuda" <<'PY'
import sys
from importlib.metadata import version
from pathlib import Path

import torch
import eole
from eole import _ops, ops

for module in (eole, _ops):
    print(module.__file__)
    assert Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert ops._CPP_OPS_AVAILABLE and torch.cuda.is_available()
for name in ("eole", "torch", "triton", "fla-core"):
    print(f"- {name} {version(name)}")
print(f"- Python {sys.version.split()[0]}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name()}")
assert version("torch").split("+")[0] == sys.argv[1]
assert torch.version.cuda == sys.argv[2]
assert version("fla-core") == "0.6.2"
tag = "cu" + torch.version.cuda.replace(".", "") + "torch" + "".join(sys.argv[1].split(".")[:2])
assert version("eole").endswith("+" + tag)
PY

export HF_HUB_OFFLINE=1 EOLE_TORCH_COMPILE=0
gdn=tests/test_gated_delta_net_dispatch.py
dispatch="$gdn::TestGatedDeltaNetDispatch"
"$python" -m pytest -q -rs --disable-warnings --strict-markers --junitxml=report.xml \
    tests/test_marlin_launch.py \
    "$gdn::test_fla_fast_paths_loaded" \
    "$dispatch::test_real_cuda_fla_fullgraph_decode_preserves_caches" \
    "$dispatch::test_real_cuda_fla_forward_backward_matches_cpu" \
    tests/test_post_training_gate.py::test_cached_response_logprobs \
    tests/test_post_training_gate.py::test_cuda_train_reload_validate_predict
"$python" - <<'PY'
import xml.etree.ElementTree as ET

skips = ET.parse("report.xml").findall(".//skipped")
print(f"Skipped checks: {len(skips)}")
if skips:
    raise SystemExit("Required wheel checks were skipped")
PY
