from pathlib import Path
from unittest.mock import patch

import pytest
from safetensors.torch import save_file
import torch

from eole.models.checkpoint_io import load_safetensors_shards
from tools.shard_checkpoint import shard_checkpoint


def test_repack_eole_checkpoint(tmp_path):
    source = Path(__file__).parent / "test_model"
    out = tmp_path / "repacked"
    count = shard_checkpoint(source, out, 1024**2)
    before, original = load_safetensors_shards(source)
    after, repacked = load_safetensors_shards(out)
    assert len(after) == count > 1
    assert original.keys() == repacked.keys()
    for key in original:
        a = before[original[key]].get_tensor(key)
        b = after[repacked[key]].get_tensor(key)
        assert a.dtype == b.dtype and torch.equal(a, b)
    for name in ("config.json", "vocab.json"):
        assert (source / name).read_bytes() == (out / name).read_bytes()
    with pytest.raises(FileExistsError):
        shard_checkpoint(source, out, 10)


def test_failed_repack_does_not_publish(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    out = tmp_path / "out"
    for name in ("config.json", "vocab.json"):
        (src / name).write_text("{}")
    for i in range(2):
        save_file({"weight": torch.arange(5)}, src / f"model.{i:02d}.safetensors")
    with pytest.raises(ValueError, match="Duplicate"):
        shard_checkpoint(src, out, 1)
    assert not out.exists()
    save_file({"bias": torch.ones(3)}, src / "model.01.safetensors")
    with patch("tools.shard_checkpoint.save_file", side_effect=OSError("disk full")), pytest.raises(OSError):
        shard_checkpoint(src, out, 1)
    assert list(tmp_path.iterdir()) == [src]
    assert shard_checkpoint(src, out, 1) == 2
    assert shard_checkpoint(out, tmp_path / "merged", 1024) == 1
