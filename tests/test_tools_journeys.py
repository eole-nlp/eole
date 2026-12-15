"""Tool journeys over the checked-in test model.

These journeys replace the last hand-written shell steps of the PR
workflow: they drive the ``embeddings_to_torch`` and ``extract_embeddings``
console commands in fresh subprocesses against the RNN checkpoint
committed under ``tests/``. ``embeddings_to_torch`` must map the glove
vectors of the matching vocabulary tokens to their exact rows, and
``extract_embeddings`` must dump the checkpoint's own embedding matrices
as one line per vocabulary token, carrying that token and its
checkpoint-sized vector. The journeys run on CPU in fresh subprocesses
(see ``tests/journey_utils``) and are marked ``cpu_journey``.
"""

import json
import math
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


def glove_vectors():
    """The checked-in glove fixture, as a token-to-vector mapping."""
    vectors = {}
    for line in GLOVE.read_text().splitlines():
        fields = line.split()
        vectors[fields[0]] = [float(value) for value in fields[1:]]
    return vectors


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
    glove = glove_vectors()
    dim = len(next(iter(glove.values())))
    for suffix, side in ((".enc.pt", "src"), (".dec.pt", "tgt")):
        tensor_file = Path(f"{output}{suffix}")
        assert tensor_file.is_file(), f"missing {tensor_file}"
        embeddings = torch.load(tensor_file)
        assert embeddings.shape == (
            len(vocab[side]),
            dim,
        ), f"the {side} tensor must hold one {dim}-dim row per vocab token, got {tuple(embeddings.shape)}"
        matched = [token for token in vocab[side] if token in glove]
        assert matched, f"the glove fixture shares no token with the {side} vocabulary"
        for token in matched:
            torch.testing.assert_close(
                embeddings[vocab[side].index(token)],
                torch.tensor(glove[token]),
                msg=lambda message, token=token, side=side: (
                    f"the glove vector of {token!r} landed on the wrong {side} row: {message}"
                ),
            )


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
    config = json.loads((TEST_MODEL / "config.json").read_text())
    dim = config["model"]["embeddings"]["word_vec_size"]
    for side in ("src", "tgt"):
        path = tmp_path / f"{side}_embeddings.txt"
        assert path.is_file(), f"missing {path}"
        lines = path.read_text().splitlines()
        assert len(lines) == len(
            vocab[side]
        ), f"{len(lines)} {side} embedding lines for {len(vocab[side])} vocab tokens"
        for i, line in enumerate(lines):
            fields = line.split()
            assert len(fields) == dim + 1, f"{side} line {i} must be a token plus {dim} values"
            assert (
                fields[0] == vocab[side][i]
            ), f"{side} line {i} must carry the vocab token {vocab[side][i]!r}, got {fields[0]!r}"
            values = [float(value) for value in fields[1:]]
            assert all(math.isfinite(value) for value in values), f"{side} line {i} has non-finite values"
