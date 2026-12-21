"""Validate the set of required tensors in sharded checkpoints."""

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from eole.models.checkpoint_io import CheckpointLoader
from eole.modules.mlp.lora import Embedding


class Model(nn.Module):
    def _checkpoint_key_for_param(self, name):
        return name.replace("projection.", "head.")


def test_strict_reports_missing_and_unexpected_keys_across_shards(tmp_path):
    model = Model()
    model.projection = nn.Linear(2, 2)
    save_file({"head.weight": torch.eye(2)}, tmp_path / "model.00.safetensors")
    save_file({"old.weight": torch.ones(2)}, tmp_path / "model.01.safetensors")
    with pytest.raises(RuntimeError, match=r"missing keys: head.bias; extra keys: old.weight"):
        CheckpointLoader(model).load(tmp_path, strict=True)
    loaded = CheckpointLoader(model).load(tmp_path, strict=False)
    assert set(loaded) == {"head.weight"}
    torch.testing.assert_close(model.projection.weight, torch.eye(2))


def test_strict_requires_persistent_buffers_only(tmp_path):
    model = Model()
    model.register_buffer("cache", torch.zeros(1), persistent=False)
    model.register_buffer("scale", torch.tensor(0.0))
    path = tmp_path / "model.00.safetensors"
    save_file({}, path)
    with pytest.raises(RuntimeError, match="missing keys: scale"):
        CheckpointLoader(model).load(tmp_path, strict=True)
    save_file({"scale": torch.tensor(2.0)}, path)
    CheckpointLoader(model).load(tmp_path, strict=True)
    assert model.scale.item() == 2


def test_tied_generator_still_requires_bias_and_one_copy_of_weight(tmp_path):
    model = Model()
    model.embedding = nn.Embedding(2, 2)
    model.generator = nn.Linear(2, 2)
    model.generator.weight = model.embedding.weight
    path = tmp_path / "model.00.safetensors"
    save_file({"embedding.weight": torch.eye(2), "generator.bias": torch.ones(2)}, path)
    CheckpointLoader(model).load(tmp_path, strict=True)
    torch.testing.assert_close(model.generator.weight, torch.eye(2))
    save_file({"embedding.weight": torch.eye(2)}, path)
    with pytest.raises(RuntimeError, match="missing keys: generator.bias"):
        CheckpointLoader(model).load(tmp_path, strict=True)
    save_file({"generator.bias": torch.ones(2)}, path)
    with pytest.raises(RuntimeError, match="missing keys: embedding.weight"):
        CheckpointLoader(model).load(tmp_path, strict=True)


def test_lora_allows_fresh_adapters_but_requires_complete_base(tmp_path):
    model = Model()
    model.embedding = Embedding(4, 2, r=1)
    path = tmp_path / "model.00.safetensors"
    state = model.state_dict()
    save_file({"embedding.weight": state["embedding.weight"]}, path)
    CheckpointLoader(model).load(tmp_path, strict=True)
    for missing in ("embedding.lora_B", "embedding.weight"):
        save_file({key: value for key, value in state.items() if key != missing}, path)
        with pytest.raises(RuntimeError, match=f"missing keys: {missing}"):
            CheckpointLoader(model).load(tmp_path, strict=True)


def test_gptq_group_indices_required_for_activation_reordering(tmp_path):
    model = Model()
    model.projection = nn.Module()
    model.projection.checkpoint_weight_layout = "gptq"
    model.projection.register_buffer("g_idx", torch.zeros(2, dtype=torch.int32))
    save_file({}, tmp_path / "model.00.safetensors")
    model.projection.desc_act = False
    CheckpointLoader(model).load(tmp_path, strict=True)
    model.projection.desc_act = True
    with pytest.raises(RuntimeError, match="missing keys: head.g_idx"):
        CheckpointLoader(model).load(tmp_path, strict=True)
