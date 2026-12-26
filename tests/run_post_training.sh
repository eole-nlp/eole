#!/usr/bin/env bash
# Run only required cases. A skipped case cannot qualify a release.
set -euo pipefail
export HF_HUB_OFFLINE=1 EOLE_TORCH_COMPILE=0
case "$1" in
  training)
    cases=(tests/test_post_training_gate.py::test_train_reload_validate_predict
           tests/test_reset_optim.py tests/test_dpo_resume.py tests/test_grpo_resume.py
           tests/test_packed_resume.py::test_packed_checkpoint_publication_and_exact_resume)
    cases+=(tests/test_conversation_resume.py)
    ;;
  gemma3) cases=(tests/test_translategemma.py) ;;
  cuda) cases=(tests/test_post_training_gate.py::test_cached_response_logprobs) ;;
  *) echo "Expected training, gemma3 or cuda" >&2; exit 2 ;;
esac
echo "### $1 on $(git rev-parse HEAD)"
python - <<'PY'
from importlib.metadata import PackageNotFoundError, version
import platform
import torch

print(platform.platform(), platform.python_version())
for name in ("torch", "torchvision", "transformers", "tokenizers", "torch-optimi", "triton"):
    try:
        print(f"- {name} {version(name)}")
    except PackageNotFoundError:
        pass
for i in range(torch.cuda.device_count()):
    print(f"- CUDA {torch.version.cuda} / {torch.cuda.get_device_name(i)}")
PY
report=$(mktemp)
cleanup() {
    rm -f -- "$report"
    echo '```'
}
trap cleanup EXIT
echo '```text'
python -m pytest -q -rs --disable-warnings --strict-markers --junitxml="$report" "${cases[@]}"
python - "$report" <<'PY'
import sys
import xml.etree.ElementTree as ET

skips = ET.parse(sys.argv[1]).findall(".//skipped")
print(f"Skipped checks: {len(skips)}")
if skips:
    raise SystemExit("Required post-training checks were skipped")
PY
