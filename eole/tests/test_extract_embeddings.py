"""`eole model extract_embeddings` loads a checkpoint through CheckpointLoader.

The command used to call `BaseModel.load_safe_state_dict`, which the checkpoint
loader now owns; running the command is what keeps that wiring honest.
"""

from types import SimpleNamespace

from eole.bin.model.extract_embeddings import ExtractEmbeddings

TEST_MODEL = "eole/tests/test_model"


def test_extract_embeddings_writes_both_sides(tmp_path):
    args = SimpleNamespace(model=TEST_MODEL, output_dir=str(tmp_path), gpu=-1)

    ExtractEmbeddings.run(args)

    source = (tmp_path / "src_embeddings.txt").read_text(encoding="utf-8")
    target = (tmp_path / "tgt_embeddings.txt").read_text(encoding="utf-8")

    assert source.splitlines()
    assert target.splitlines()
    # "<token> <float> <float> ..." per line
    token, *values = source.splitlines()[0].split()
    assert token
    assert float(values[0]) == float(values[0])
