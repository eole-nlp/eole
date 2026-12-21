from types import SimpleNamespace

import pytest
import yaml

from eole.bin.convert.convert_onmt_config import OnmtConfigConverter
from eole.config.run import TrainConfig


@pytest.mark.parametrize(
    "positions,kind", [(-1, "Rotary"), (-2, "Alibi"), (0, "SinusoidalInterleaved"), (8, "Relative")]
)
def test_position_conversion(tmp_path, positions, kind):
    args = SimpleNamespace(input=tmp_path / "input.yaml", output=tmp_path / "output.yaml", architecture="transformer")
    config = dict(data={}, src_vocab="src", tgt_vocab="tgt", max_relative_positions=positions, save_model="run")
    args.input.write_text(yaml.safe_dump(config))
    OnmtConfigConverter.run(args)
    converted = TrainConfig.model_validate(yaml.safe_load(args.output.read_text()))
    assert converted.training.model_path == "run"
    assert converted.model.embeddings.position_encoding_type == kind
    assert converted.model.embeddings.n_positions == (positions if positions > 0 else None)


def test_invalid_config_does_not_replace_output(tmp_path):
    args = SimpleNamespace(input=tmp_path / "input.yaml", output=tmp_path / "output.yaml", architecture="transformer")
    args.input.write_text("data: {}\nheads: invalid\n")
    args.output.write_text("keep")
    with pytest.raises(ValueError):
        OnmtConfigConverter.run(args)
    assert args.output.read_text() == "keep"
