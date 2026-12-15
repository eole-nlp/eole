import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.translation.engines import CTranslate2Translator, VLLMTranslator


def tokenizer():
    tok = Mock(eos_token_id=1, unk_token_id=3)
    tok.convert_tokens_to_ids.return_value = 107
    tok.convert_ids_to_tokens.side_effect = lambda row: [str(x) for x in row]
    return tok


def test_ct2_greedy(monkeypatch):
    ct2 = Mock()
    model = ct2.Generator.return_value
    model.compute_type = "bfloat16"
    model.generate_batch.return_value = [SimpleNamespace(sequences_ids=[[8, 9]])]
    monkeypatch.setitem(sys.modules, "ctranslate2", ct2)
    engine = CTranslate2Translator("converted", tokenizer(), 17, "cuda:0")
    assert engine.generate([[2, 5]]) == [[8, 9]]
    model.generate_batch.assert_called_once_with(
        [["2", "5"]],
        beam_size=1,
        sampling_topk=1,
        include_prompt_in_result=False,
        end_token=[1, 107],
        return_end_token=False,
        min_length=0,
        max_length=17,
    )
    engine.close()
    model.unload_model.assert_called_once()
    with pytest.raises(RuntimeError, match="Expected float32"):
        CTranslate2Translator("converted", tokenizer(), 17, "cpu")


def test_vllm_uses_rendered_ids_and_removes_turn_end(monkeypatch):
    vllm = Mock()
    model = vllm.LLM.return_value
    model.generate.return_value = [
        SimpleNamespace(outputs=[SimpleNamespace(token_ids=(6, 107))]),
        SimpleNamespace(outputs=[SimpleNamespace(token_ids=(7, 8, 1))]),
    ]
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    engine = VLLMTranslator("snapshot", tokenizer(), 17, "cuda:0")
    assert engine.generate([[2, 5], [2, 4, 3]]) == [[6], [7, 8]]
    model.generate.assert_called_once_with(
        [{"prompt_token_ids": [2, 5]}, {"prompt_token_ids": [2, 4, 3]}],
        sampling_params=vllm.SamplingParams.return_value,
        use_tqdm=False,
    )
    vllm.SamplingParams.assert_called_once_with(
        temperature=0.0,
        max_tokens=17,
        stop_token_ids=[1, 107],
        detokenize=False,
        n=1,
    )
    assert vllm.LLM.call_args.kwargs["enable_prefix_caching"] is False
    with pytest.raises(ValueError, match="CUDA"):
        VLLMTranslator("snapshot", tokenizer(), 17, "cpu")


@pytest.mark.parametrize(
    ("device", "profile", "compiled"),
    [("cuda:0", "", True), ("cuda:0", "eager", False), ("cpu", "", False)],
)
def test_compare_selects_eole_profile(tmp_path, device, profile, compiled):
    root = Path(__file__).resolve().parents[1]
    interpreter = tmp_path / "python"
    interpreter.write_text(
        '#!/bin/bash\nif [[ "$2" == benchmarks.translation.run ]]; then\n'
        '  printf "%s %s %s\\n" "$EOLE_TORCH_COMPILE" "$EOLE_COMPILE_MODE" "$*" >>"$TRACE"\nfi\n'
    )
    interpreter.chmod(0o755)
    trace = tmp_path / "calls"
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": "0",
        "DEVICE": device,
        "TG": str(tmp_path),
        "DATA": str(tmp_path / "data"),
        "RESULTS": str(tmp_path / "results"),
        "TRACE": str(trace),
        "BATCH_SIZES": "8",
        "ENGINES": "eole transformers",
        "EOLE_PYTHON": str(interpreter),
        "HF_PYTHON": str(interpreter),
        "EOLE_PROFILE": profile,
        "EOLE_CONTEXT_LENGTH": "512",
    }
    subprocess.run(["bash", "benchmarks/translation/compare.sh"], cwd=root, env=env, check=True)
    eole, transformers = trace.read_text().splitlines()
    assert eole.startswith(f"{int(compiled)} 0 ")
    assert ("--eole-flash" in eole) is compiled
    assert "--eole-context-length 512" in eole
    assert transformers.startswith("0 0 ") and "--eole-flash" not in transformers
