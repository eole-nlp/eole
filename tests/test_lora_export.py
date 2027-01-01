"""Export single- and multi-shard LoRA checkpoints without external weights."""

import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models
import torch

from eole.bin.model.lora_weights import LoraWeights
from eole.config.run import PredictConfig
from eole.predict.engine import InferenceEnginePY

PROJECTION = "decoder.transformer_layers.0.self_attn.linear_query."


@pytest.fixture
def export(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "")
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    shutil.copytree(Path(__file__).parent / "test_model_lm", base)
    adapter.mkdir()
    shutil.copyfile(base / "vocab.json", adapter / "vocab.json")
    config = json.loads((base / "config.json").read_text())
    config.update(
        training=dict(lora_rank=2, lora_alpha=3, lora_layers=["linear_query"], train_from=str(base)),
        transforms=["huggingface_tokenize"],
        transforms_configs={"huggingface_tokenize": {"path": "${MODEL_PATH}/tokenizer.json"}},
    )
    (adapter / "config.json").write_text(json.dumps(config))
    vocab = json.loads((adapter / "vocab.json").read_text())["src"]
    Tokenizer(models.WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="<unk>")).save(
        str(adapter / "tokenizer.json")
    )
    return SimpleNamespace(
        base_model=str(base), lora_weights=str(adapter), output=str(tmp_path / "out"), action="merge"
    )


@pytest.mark.parametrize("action", ["merge", "concat"])
def test_split_bias_and_relocation(export, tmp_path, action):
    base, adapter = Path(export.base_model), Path(export.lora_weights)
    config = json.loads((adapter / "config.json").read_text())
    config["training"]["update_vocab"] = True
    config["training"]["reset_optim"] = "states"
    config["src_vocab"] = "${MODEL_PATH}/vocab.txt"
    (adapter / "config.json").write_text(json.dumps(config))
    (adapter / "vocab.txt").write_text("the\n")
    alignment = Path("alignment_tokenizer/tokenizer.json")
    (adapter / alignment.parent).mkdir()
    (adapter / alignment).write_text("alignment")
    Path(export.output).mkdir()
    weights = load_file(base / "model.00.safetensors")
    weight, bias = PROJECTION + "weight", PROJECTION + "bias"
    save_file({bias: weights.pop(bias)}, base / "model.01.safetensors")
    save_file(weights, base / "model.00.safetensors")
    a = torch.arange(128).reshape(2, 64).float() / 1000
    b = torch.eye(64, 2)
    trained = torch.ones(64)
    save_file({PROJECTION + "lora_A": a, PROJECTION + "lora_B": b, bias: trained}, adapter / "model.00.safetensors")
    torch.save({"training_step": 7}, adapter / "optimizer.pt")
    export.action = action
    LoraWeights.run(export)
    moved = Path(export.output).rename(tmp_path / "deployed")
    shutil.rmtree(adapter)
    shutil.rmtree(base)
    metadata = json.loads((moved / "config.json").read_text())
    assert metadata["training"].get("update_vocab", False) == (action == "concat")
    assert metadata["src_vocab"] == "${MODEL_PATH}/vocab.txt"
    assert (moved / "vocab.txt").read_text() == "the\n"
    assert (moved / alignment).read_text() == "alignment"
    first, second = [load_file(path) for path in sorted(moved.glob("model.*.safetensors"))]
    assert set(second) == {bias} and bias not in first
    torch.testing.assert_close(second[bias], trained)
    if action == "concat":
        assert torch.load(moved / "optimizer.pt", weights_only=True)["training_step"] == 7
        torch.testing.assert_close(first[weight], weights[weight])
        torch.testing.assert_close(first[PROJECTION + "lora_A"], a)
        torch.testing.assert_close(first[PROJECTION + "lora_B"], b)
        return
    assert not (moved / "optimizer.pt").exists()
    assert not any("lora_" in key for key in first)
    torch.testing.assert_close(first[weight], weights[weight] + (b @ a) * 1.5)
    config = PredictConfig(model_path=str(moved), src="in-memory", gpu_ranks=[], beam_size=1, top_k=1, max_length=4)
    engine = InferenceEnginePY(config)
    try:
        _, _, predictions = engine.infer_list(["the"])
        assert len(predictions) == len(predictions[0]) == 1
    finally:
        engine.terminate()


@pytest.mark.parametrize("name", ["embeddings", "embed_positions", "pos_embed", "class_embedding"])
def test_embedding_orientation_and_estimator(export, name):
    key = f"encoder.{name}."
    width = 3 if name == "embeddings" else 4
    save_file({key + "weight": torch.zeros(4, width)}, Path(export.base_model) / "model.00.safetensors")
    a = torch.arange(8).reshape(2, 4).float()
    b = torch.eye(width, 2)
    save_file(
        {key + "lora_A": a, key + "lora_B": b, "estimator.bias": torch.ones(1)},
        Path(export.lora_weights) / "model.00.safetensors",
    )
    LoraWeights.run(export)
    result = load_file(Path(export.output) / "model.00.safetensors")
    torch.testing.assert_close(result[key + "weight"], (b @ a).T * 1.5)
    torch.testing.assert_close(result["estimator.bias"], torch.ones(1))


@pytest.mark.parametrize("problem", ["Missing LoRA factors", "Unmatched adapter parameters", "LoRA shape mismatch"])
def test_invalid_adapter_never_publishes(export, problem):
    prefix = "unknown." if problem.startswith("Unmatched") else PROJECTION
    tensors = {prefix + "lora_A": torch.ones(2, 1)}
    if not problem.startswith("Missing"):
        tensors[prefix + "lora_B"] = torch.ones(64, 2)
    save_file(tensors, Path(export.lora_weights) / "model.00.safetensors")
    with pytest.raises(ValueError, match=problem):
        LoraWeights.run(export)
    assert not Path(export.output).exists()


def test_missing_tokenizer_never_publishes(export):
    (Path(export.lora_weights) / "tokenizer.json").unlink()
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        LoraWeights.run(export)
    assert not Path(export.output).exists()


def test_nonempty_output_is_untouched(export):
    output = Path(export.output)
    output.mkdir()
    existing = output / "model.01.safetensors"
    existing.write_bytes(b"existing")
    with pytest.raises(ValueError, match="empty output"):
        LoraWeights.run(export)
    assert existing.read_bytes() == b"existing"


def test_subword_files_with_same_name(export):
    adapter = Path(export.lora_weights)
    config = json.loads((adapter / "config.json").read_text())
    config["transforms"] = ["bpe"]
    config["transforms_configs"] = {"bpe": {}}
    for side in ("src", "tgt"):
        (adapter / side).mkdir()
        (adapter / side / "codes").write_text(side)
        config["transforms_configs"]["bpe"][side + "_subword_model"] = "${MODEL_PATH}/" + side + "/codes"
    (adapter / "config.json").write_text(json.dumps(config))
    save_file(
        {PROJECTION + "lora_A": torch.zeros(2, 64), PROJECTION + "lora_B": torch.zeros(64, 2)},
        adapter / "model.00.safetensors",
    )
    LoraWeights.run(export)
    output = Path(export.output)
    settings = json.loads((output / "config.json").read_text())["transforms_configs"]["bpe"]
    for side in ("src", "tgt"):
        relative = settings[side + "_subword_model"].removeprefix("${MODEL_PATH}/")
        assert (output / relative).read_text() == side


def test_symlink_output_rejected_before_loading(export):
    output = Path(export.output)
    target = output.with_name("empty")
    target.mkdir()
    try:
        output.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(str(exc))
    with pytest.raises(ValueError, match="symlink"):
        LoraWeights.run(export)
    assert output.is_symlink() and not any(target.iterdir())
