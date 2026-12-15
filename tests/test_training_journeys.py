"""Tiny end-to-end CPU training journeys over the ``tests/data`` corpus.

These journeys replace the hand-written training blocks the PR workflow used
to run as sequential shell steps: each one trains a small model for a few
steps through the ``eole`` console script and asserts that a checkpoint and
the requested artifacts (tensorboard scalars, validation dumps) come out.
The variants keep the coverage the shell steps had, several of which no
other test exercises: relative, rotary and alibi position encodings, RNN
coverage attention, decoder-only language modelling, and resuming from a
checkpoint with a changed vocabulary (``train_from`` + ``update_vocab``).

All journeys share one vocabulary built once per session by the
``shared_vocab`` fixture, run on CPU in fresh subprocesses (see
``tests/journey_utils``), and are marked ``cpu_journey`` so the GPU suite
skips them.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.journey_utils import ROOT, journey_environment, run_eole

pytestmark = pytest.mark.cpu_journey

DATA = ROOT / "tests" / "data"
ENVIRONMENT = journey_environment()

SEQ2SEQ_DATA = {
    "corpus_1": {"path_src": str(DATA / "src-train.txt"), "path_tgt": str(DATA / "tgt-train.txt")},
    "valid": {"path_src": str(DATA / "src-val.txt"), "path_tgt": str(DATA / "tgt-val.txt")},
}
LM_DATA = {
    "corpus_1": {"path_src": str(DATA / "src-train.txt")},
    "valid": {"path_src": str(DATA / "src-val.txt")},
}
ALIGN_DATA = {
    "corpus_align": {
        "path_src": str(DATA / "src-val.txt"),
        "path_tgt": str(DATA / "tgt-val.txt"),
        "path_align": str(DATA / "val.src-tgt.talp"),
    },
}

RNN_MODEL = {
    "architecture": "rnn",
    "hidden_size": 10,
    "embeddings": {"word_vec_size": 5, "position_encoding_type": None},
}


@pytest.fixture(scope="session")
def shared_vocab(tmp_path_factory):
    """The source and target vocabularies every training journey reuses."""
    vocab_dir = tmp_path_factory.mktemp("vocab")
    src_vocab = vocab_dir / "vocab.src"
    tgt_vocab = vocab_dir / "vocab.tgt"
    config = {
        "save_data": str(vocab_dir / "data"),
        "src_vocab": str(src_vocab),
        "tgt_vocab": str(tgt_vocab),
        "n_sample": 5000,
        "data": SEQ2SEQ_DATA,
    }
    config_path = vocab_dir / "build_vocab.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    run_eole(ENVIRONMENT, "build_vocab", "-c", str(config_path))
    for vocab in (src_vocab, tgt_vocab):
        lines = vocab.read_text().splitlines()
        assert lines, f"{vocab} is empty"
    return vocab_dir


def training_config(
    model,
    training,
    vocab_src,
    vocab_tgt,
    data=SEQ2SEQ_DATA,
    src_vocab_size=1000,
    tgt_vocab_size=1000,
    **top_level,
):
    """Assemble one tiny-training config, mirroring the shell steps' values."""
    config = {
        "src_vocab": str(vocab_src),
        "tgt_vocab": str(vocab_tgt),
        "src_vocab_size": src_vocab_size,
        "tgt_vocab_size": tgt_vocab_size,
        "report_every": 5,
        "data": data,
        "training": training,
    }
    if model is not None:
        # A ``train_from`` resume reads the model architecture from the
        # checkpoint and runs without a model section.
        config["model"] = model
    config.update(top_level)
    return config


def run_training(run_dir, config):
    """Train from ``config`` and return the completed subprocess."""
    config_path = Path(run_dir) / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    return run_eole(ENVIRONMENT, "train", "-c", str(config_path))


def assert_checkpoint(model_path, step):
    """The weights saved at ``step`` exist; return their path."""
    weights = Path(model_path) / f"step_{step}" / "model.00.safetensors"
    assert weights.is_file(), f"missing checkpoint {weights}"
    return weights


def checkpoint_vocab(model_path, step):
    """The vocabulary a checkpoint saved at ``step``, as it trained with it."""
    vocab_path = Path(model_path) / f"step_{step}" / "vocab.json"
    assert vocab_path.is_file(), f"missing vocabulary {vocab_path}"
    return json.loads(vocab_path.read_text())


def run_tensorboard_checks(log_dir, checks):
    """Run the tensorboard scalar checks of ``tests/test_events.py``."""
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests" / "test_events.py"),
            "--logdir",
            str(log_dir),
            "--tensorboard_checks",
            checks,
        ],
        cwd=ROOT,
        env=ENVIRONMENT,
        capture_output=True,
        text=True,
    )
    assert (
        result.returncode == 0
    ), f"tensorboard {checks} checks failed:\n{result.stdout[-1500:]}\n{result.stderr[-1500:]}"


def base_training(model_path, **training):
    return {
        "batch_size": 10,
        "num_workers": 0,
        "bucket_size": 1024,
        "train_steps": 10,
        "model_path": str(model_path),
        **training,
    }


def test_rnn_trains_and_logs(tmp_path, shared_vocab):
    model_path = tmp_path / "model"
    log_dir = tmp_path / "logs"
    config = training_config(
        RNN_MODEL,
        base_training(model_path),
        shared_vocab / "vocab.src",
        shared_vocab / "vocab.tgt",
        tensorboard=True,
        tensorboard_log_dir=str(log_dir),
    )
    run_training(tmp_path, config)
    assert_checkpoint(model_path, 10)
    run_tensorboard_checks(log_dir, "train")


def test_rnn_trains_with_validation(tmp_path, shared_vocab):
    model_path = tmp_path / "model"
    log_dir = tmp_path / "logs"
    config = training_config(
        RNN_MODEL,
        base_training(model_path, valid_steps=5),
        shared_vocab / "vocab.src",
        shared_vocab / "vocab.tgt",
        tensorboard=True,
        tensorboard_log_dir=str(log_dir),
    )
    run_training(tmp_path, config)
    assert_checkpoint(model_path, 10)
    run_tensorboard_checks(log_dir, "train")
    run_tensorboard_checks(log_dir, "valid")


def test_rnn_trains_with_coverage_attention(tmp_path, shared_vocab):
    model_path = tmp_path / "model"
    model = {
        **RNN_MODEL,
        "decoder": {"coverage_attn": True, "lambda_coverage": 0.1},
    }
    config = training_config(model, base_training(model_path), shared_vocab / "vocab.src", shared_vocab / "vocab.tgt")
    run_training(tmp_path, config)
    assert_checkpoint(model_path, 10)


def test_transformer_trains_with_alignment_loss(tmp_path, shared_vocab):
    # The default architecture (transformer) trains on an aligned corpus with
    # the attention-alignment loss and scheduled dropout steps.
    model_path = tmp_path / "model"
    model = {
        "layers": 4,
        "hidden_size": 16,
        "transformer_ff": 64,
        "embeddings": {"word_vec_size": 16},
        "encoder": {"encoder_type": "transformer", "heads": 2},
        "decoder": {
            "decoder_type": "transformer",
            "lambda_align": 0.05,
            "alignment_layer": 2,
            "alignment_heads": 0,
            "heads": 2,
        },
    }
    training = base_training(
        model_path,
        dropout_steps=[0, 3, 7],
        dropout=[0.3, 0.2, 0.1],
        attention_dropout=[0.2, 0.2, 0.1],
    )
    config = training_config(model, training, shared_vocab / "vocab.src", shared_vocab / "vocab.tgt", data=ALIGN_DATA)
    run_training(tmp_path, config)
    assert_checkpoint(model_path, 10)


POSITION_ENCODINGS = [
    pytest.param(
        {"position_encoding_type": "SinusoidalInterleaved"},
        {},
        {"accum_count": [2, 4, 8], "accum_steps": [0, 3, 7]},
        id="sinusoidal-interleaved",
    ),
    pytest.param({"position_encoding_type": "Relative", "n_positions": 8}, {}, {}, id="relative"),
    pytest.param({"position_encoding_type": "Rotary"}, {"rope_config": {}}, {}, id="rotary"),
    pytest.param({"position_encoding_type": "Alibi"}, {}, {}, id="alibi"),
]


@pytest.mark.parametrize("embeddings, model_extra, training_extra", POSITION_ENCODINGS)
def test_transformer_scores_and_logs_every_position_encoding(
    tmp_path, shared_vocab, embeddings, model_extra, training_extra
):
    # Every position encoding trains with BLEU/TER validation scoring, and
    # the checks confirm the scorers and the train scalars reached tensorboard.
    model_path = tmp_path / "model"
    log_dir = tmp_path / "logs"
    dump_preds = tmp_path / "dump_preds"
    model = {
        "architecture": "transformer",
        "layers": 4,
        "heads": 2,
        "hidden_size": 16,
        "transformer_ff": 64,
        "embeddings": {"word_vec_size": 16, **embeddings},
        "encoder": {"encoder_type": "transformer", "heads": 2},
        "decoder": {"decoder_type": "transformer", "heads": 2},
        **model_extra,
    }
    training = base_training(model_path, valid_steps=5, **training_extra)
    config = training_config(
        model,
        training,
        shared_vocab / "vocab.src",
        shared_vocab / "vocab.tgt",
        valid_metrics=["BLEU", "TER"],
        scoring_debug=True,
        dump_preds=str(dump_preds),
        tensorboard=True,
        tensorboard_log_dir=str(log_dir),
    )
    run_training(tmp_path, config)
    assert_checkpoint(model_path, 10)
    run_tensorboard_checks(log_dir, "valid_metrics")
    dumped = sorted(dump_preds.glob("preds.valid_step_*.txt"))
    assert dumped, f"no validation predictions dumped under {dump_preds}"
    for path in dumped:
        assert path.stat().st_size > 0, f"{path} is empty"


def test_decoder_only_lm_trains(tmp_path, shared_vocab):
    # A decoder-only transformer (no encoder) trains on the source-only corpus.
    model_path = tmp_path / "model"
    model = {
        "layers": 2,
        "hidden_size": 16,
        "transformer_ff": 64,
        "embeddings": {"word_vec_size": 16},
        "encoder": None,
        "decoder": {"decoder_type": "transformer", "heads": 4},
    }
    config = training_config(
        model,
        base_training(model_path),
        shared_vocab / "vocab.src",
        shared_vocab / "vocab.src",
        data=LM_DATA,
    )
    run_training(tmp_path, config)
    assert_checkpoint(model_path, 10)


def test_train_from_grows_the_vocabulary(tmp_path, shared_vocab):
    # A checkpoint resumes with a grown vocabulary: the cap lifts at resume
    # time so the new token (and the tokens the first run pruned) really
    # enter the model, and the resumed training saves the later checkpoint.
    model_path = tmp_path / "model"
    vocab_src = tmp_path / "vocab.src"
    vocab_tgt = tmp_path / "vocab.tgt"
    vocab_src.write_text((shared_vocab / "vocab.src").read_text())
    vocab_tgt.write_text((shared_vocab / "vocab.tgt").read_text())

    config = training_config(
        RNN_MODEL,
        base_training(model_path, save_checkpoint_steps=10),
        vocab_src,
        vocab_tgt,
    )
    run_training(tmp_path, config)
    assert_checkpoint(model_path, 10)
    before = checkpoint_vocab(model_path, 10)

    vocab_src.write_text("new_tok\t100000000\n" + vocab_src.read_text())
    # The resume caps the vocabulary at the full grown file, not at the
    # 1000 tokens the first run kept: the update must add rows, and a
    # displaced-token reshuffle would not pass the assertions below.
    resume_size = max(len(vocab_src.read_text().splitlines()), len(vocab_tgt.read_text().splitlines())) + 10
    training = base_training(
        model_path,
        train_steps=20,
        save_checkpoint_steps=10,
        train_from=str(model_path / "step_10"),
        update_vocab=True,
        reset_optim="states",
    )
    config = training_config(
        None, training, vocab_src, vocab_tgt, src_vocab_size=resume_size, tgt_vocab_size=resume_size
    )
    run_training(tmp_path, config)
    assert_checkpoint(model_path, 20)
    after = checkpoint_vocab(model_path, 20)
    assert "new_tok" in after["src"], "the new token never entered the source vocabulary"
    assert "new_tok" not in after["tgt"], "the target vocabulary gained a token it was never given"
    assert len(after["src"]) > len(before["src"]), "the source vocabulary did not grow"


def test_train_from_grows_the_lm_vocabulary(tmp_path, shared_vocab):
    # The same resume-with-grown-vocabulary journey on a decoder-only model,
    # where the source and the target share one vocabulary file.
    model_path = tmp_path / "model"
    vocab_src = tmp_path / "vocab.src"
    vocab_src.write_text((shared_vocab / "vocab.src").read_text())

    model = {
        "layers": 2,
        "hidden_size": 16,
        "transformer_ff": 64,
        "embeddings": {"word_vec_size": 16},
        "encoder": None,
        "decoder": {"decoder_type": "transformer", "heads": 4},
    }
    config = training_config(
        model,
        base_training(model_path, save_checkpoint_steps=10),
        vocab_src,
        vocab_src,
        data=LM_DATA,
    )
    run_training(tmp_path, config)
    assert_checkpoint(model_path, 10)
    before = checkpoint_vocab(model_path, 10)

    vocab_src.write_text("new_tok2\t100000000\n" + vocab_src.read_text())
    resume_size = len(vocab_src.read_text().splitlines()) + 10
    training = base_training(
        model_path,
        train_steps=20,
        save_checkpoint_steps=10,
        train_from=str(model_path / "step_10"),
        update_vocab=True,
        reset_optim="states",
    )
    config = training_config(
        None,
        training,
        vocab_src,
        vocab_src,
        data=LM_DATA,
        src_vocab_size=resume_size,
        tgt_vocab_size=resume_size,
    )
    run_training(tmp_path, config)
    assert_checkpoint(model_path, 20)
    after = checkpoint_vocab(model_path, 20)
    for side in ("src", "tgt"):
        assert "new_tok2" in after[side], f"the new token never entered the {side} vocabulary"
        assert len(after[side]) > len(before[side]), f"the {side} vocabulary did not grow"


def test_train_dumps_a_transformed_sample_and_exits(tmp_path, shared_vocab):
    # The ``n_sample`` mode: train transforms a sample of the corpus, dumps
    # it under ``save_data`` and exits before any training, so no checkpoint
    # may appear.
    save_data = tmp_path / "train.check"
    model_path = tmp_path / "model"
    config = training_config(
        {"architecture": "rnn"},
        {"num_workers": 0, "bucket_size": 1024, "model_path": str(model_path)},
        shared_vocab / "vocab.src",
        shared_vocab / "vocab.tgt",
        n_sample=30,
        save_data=str(save_data),
    )
    result = run_training(tmp_path, config)
    assert "Sample saved" in result.stdout + result.stderr, "the sample dump never ran"
    for side in ("src", "tgt"):
        sample = save_data / "samples" / "sample" / f"corpus_1.sample.{side}"
        assert sample.is_file(), f"missing dumped sample {sample}"
        assert sample.stat().st_size > 0, f"the dumped {side} sample is empty"
    assert not any(model_path.glob("step_*")), "the sample dump must not create checkpoints"
