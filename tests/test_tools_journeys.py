"""Tool journeys over the checked-in test model.

These journeys replace the last hand-written shell steps of the PR
workflow: they drive the ``embeddings_to_torch`` and ``extract_embeddings``
console commands in fresh subprocesses against the RNN checkpoint
committed under ``tests/``. ``embeddings_to_torch`` must produce one
glove-sized tensor row per vocabulary token (with the matched vectors in
it), and ``extract_embeddings`` must dump the checkpoint's own embedding
matrices as one line per vocabulary token. The journeys run on CPU in
fresh subprocesses (see ``tests/journey_utils``) and are marked
``cpu_journey``.
"""

import json
from pathlib import Path

import pytest
import torch

from tests.journey_utils import ROOT, journey_environment, run_eole

pytestmark = pytest.mark.cpu_journey

TEST_MODEL = ROOT / "tests" / "test_model"
GLOVE = ROOT / "tests" / "sample_glove.txt"
ENVIRONMENT = journey_environment()


def model_vocab():
    """The vocabulary of the checked-in test model."""
    return json.loads((TEST_MODEL / "vocab.json").read_text())


def test_embeddings_to_torch(tmp_path):
    output = tmp_path / "gloveembeddings"
    run_eole(
        ENVIRONMENT,
        "tools",
        "embeddings_to_torch",
        "-emb_file_enc",
        str(GLOVE),
        "-emb_file_dec",
        str(GLOVE),
        "-model_path",
        str(TEST_MODEL),
        "-output_file",
        str(output),
    )
    vocab = model_vocab()
    dim = len(GLOVE.read_text().splitlines()[0].split()) - 1
    for suffix, side in ((".enc.pt", "src"), (".dec.pt", "tgt")):
        tensor_file = Path(f"{output}{suffix}")
        assert tensor_file.is_file(), f"missing {tensor_file}"
        embeddings = torch.load(tensor_file)
        assert embeddings.shape == (
            len(vocab[side]),
            dim,
        ), f"the {side} tensor must hold one {dim}-dim row per vocab token, got {tuple(embeddings.shape)}"
        assert embeddings.count_nonzero() > 0, f"no glove vector reached the {side} tensor"


def test_extract_embeddings(tmp_path):
    run_eole(
        ENVIRONMENT,
        "model",
        "extract_embeddings",
        "-model",
        str(TEST_MODEL),
        "-output_dir",
        str(tmp_path),
    )
    vocab = model_vocab()
    for side in ("src", "tgt"):
        path = tmp_path / f"{side}_embeddings.txt"
        assert path.is_file(), f"missing {path}"
        lines = path.read_text().splitlines()
        assert len(lines) == len(
            vocab[side]
        ), f"{len(lines)} {side} embedding lines for {len(vocab[side])} vocab tokens"
        assert all(
            len(line.split()) == len(lines[0].split()) for line in lines
        ), f"the {side} embedding lines have inconsistent widths"
        assert (
            lines[0].split()[0] == vocab[side][0]
        ), f"the first {side} line must carry the first vocab token {vocab[side][0]!r}"
