"""Native prompted transcription training with a tiny local checkpoint."""

import json
import wave
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from benchmarks.audio.prepare import write_wav
from eole.config.cli import read_config_file
from eole.config.run import PredictConfig, TrainConfig
from eole.constants import CorpusTask
from eole.inputters.audio_utils import NormalizedLogMel, load_audio
from eole.inputters.dynamic_iterator import build_dynamic_dataset_iter
from eole.inputters.vocab_io import dict_to_vocabs, save_vocab
from eole.models import AudioEncoderDecoderModel
from eole.models.model_saver import get_metadata
from eole.predict import build_predictor
from eole.training.worker import TrainingInitializer, prepare_trainer

PROMPT = ["▁", "<|context|>", "<|bos|>", "<|pnc|>", "<|{transcript_mode}|>", "<|{language}|>"]
TOKENS = ["<unk>", "<pad>", "<eos>", *PROMPT[:4], "<|verbatim|>", "<|clean|>", "<|en|>", "<|auto|>", "hello", "world"]


@pytest.fixture
def job(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    monkeypatch.setenv("MODEL_PATH", str(base))
    monkeypatch.setenv("COHERE_MODEL", str(base))
    monkeypatch.setenv("COHERE_DATA", str(tmp_path))
    monkeypatch.setenv("COHERE_OUTPUT", str(tmp_path / "output"))
    specials = dict(pad_token="<pad>", eos_token="<eos>", bos_token="<|bos|>", unk_token="<unk>")
    vocabs = dict_to_vocabs(dict(src=TOKENS, tgt=TOKENS, decoder_start_token="▁", specials=specials))
    save_vocab(vocabs, vocabs["src"], base)
    tokenizer = Tokenizer(models.WordLevel(vocabs["src"].tokens_to_ids, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(TOKENS[4:11])
    tokenizer.save(str(base / "tokenizer.json"))
    (base / "alignment_tokenizer").mkdir()
    Tokenizer(models.WordLevel({"a": 0, "▁": 1})).save(str(base / "alignment_tokenizer/tokenizer.json"))
    model = dict(
        architecture="cohere_asr_v2",
        audio_features={"chunk_length": 1, "chunking": {"search_window_seconds": 0}},
        decoder_prompt=PROMPT,
        languages=["en"],
        auto_language_token="auto",
        hidden_size=16,
        heads=2,
        head_dim=8,
        transformer_ff=32,
        layers=1,
        position_encoding_type="Rotary",
        rope_config={"rotary_dim": 8},
        layer_norm="rms",
        query_norm=True,
        key_norm=True,
        embeddings={"word_vec_size": 16},
        encoder=dict(hidden_size=8, heads=1, num_mel_bins=16, subsampling_channels=4),
        decoder=dict(max_position_embeddings=32, alignment_layer=0),
        share_decoder_embeddings=True,
        alignment_head=dict(
            word_timestamp_layer=0,
            word_boundary_layer=0,
            vocab_size=2,
            hidden_size=4,
            kernel_size=3,
            word_boundary_dilations=[1],
            word_boundary_window_frames=4,
            word_boundary_penalty=0.1,
            word_boundary_min_duration_frames=1,
        ),
    )
    metadata = dict(
        model=model,
        src_vocab=None,
        share_vocab=True,
        decoder_start_token="▁",
        **specials,
        transforms=["huggingface_tokenize"],
        transforms_configs={"huggingface_tokenize": {"path": "${MODEL_PATH}/tokenizer.json"}},
        inference={"data_type": "audio"},
        training={"batch_type": "tokens"},
    )
    (base / "config.json").write_text(json.dumps(metadata))
    for name, samples in (("short", 3200), ("long", 5120)):
        write_wav(tmp_path / f"{name}.wav", torch.randn(samples))
    for split in ("train", "valid"):
        (tmp_path / f"{split}_audio_paths.txt").write_text(f"{tmp_path}/long.wav\n{tmp_path}/short.wav\n")
        (tmp_path / f"{split}_transcripts.txt").write_text("hello world\nhello\n")
    config = read_config_file(Path(__file__).parents[1] / "recipes/cohere_asr_v2/finetune.yaml")
    config["training"].update(
        gpu_ranks=[],
        compute_dtype="fp32",
        use_amp=False,
        batch_size=2,
        valid_batch_size=2,
        bucket_size=2,
        accum_count=[1],
    )
    config["inference"].update(max_length=len(PROMPT), transcript_mode="clean")
    return TrainConfig(**config)


def batches(context, task=CorpusTask.TRAIN):
    return build_dynamic_dataset_iter(context.config, context.transforms, context.vocabs, task=task)


def test_prompted_training_and_reload(job, tmp_path):
    from safetensors.torch import save_file

    config = job
    initial = TrainingInitializer(config).initialize()
    model = AudioEncoderDecoderModel.for_training(
        initial.config.model, initial.vocabs, initial.config.training, device_id=-1
    )
    # Seeded initialization visits the projection before the frozen timing heads.
    modules = [name for name, _ in model.named_children()]
    assert modules.index("encoder_projection") < modules.index("alignment_head")
    state = model.state_dict()
    del state["generator.weight"]
    save_file(state, tmp_path / "base/model.00.safetensors")
    context, trainer = prepare_trainer(config, -1)
    model = trainer.model
    assert not any(p.requires_grad for p in model.alignment_head.parameters())
    batch, _ = next(iter(batches(context)))
    valid, _ = next(iter(batches(context, CorpusTask.VALID)))
    clips = [load_audio(str(tmp_path / name)) for name in ("short.wav", "long.wav")]
    expected = NormalizedLogMel(context.config.model.audio_features, 16).batch(clips, "cpu")
    for key in ("src", "srclen"):
        torch.testing.assert_close(batch[key], expected[key])
    assert batch["srclen"].tolist() == [20, 32]
    prefix = [3, 4, 5, 6, 8, 9]
    assert batch["tgt"].tolist() == [prefix + [11, 2, 1], prefix + [11, 12, 2]]
    torch.testing.assert_close(valid["tgt"], batch["tgt"])
    assert trainer.train_loss.tgt_shift_index == model.tgt_shift == len(prefix)
    labels = batch["tgt"][:, model.tgt_shift :]
    assert labels.tolist() == [[11, 2, 1], [11, 12, 2]]
    assert next(trainer._accum_batches([(batch, 0)]))[1] == 5
    with patch.object(model.decoder, "forward", wraps=model.decoder.forward) as decode:
        output, attns, _ = model(batch["src"], batch["tgt"], batch["srclen"])
    assert decode.call_args.args[0].size(1) == batch["tgt"].size(1) - 1
    assert output.shape[:2] == labels.shape
    assert attns["std"].shape[:2] == labels.shape
    with torch.no_grad():
        _, aligned, _ = model(batch["src"], batch["tgt"], batch["srclen"], with_align=True)
    assert aligned["align"].shape == attns["std"].shape
    output.retain_grad()
    loss, stats, _ = trainer.train_loss(batch, output, attns)
    assert torch.isfinite(loss) and stats.n_tokens == 5
    loss.backward()
    assert torch.equal(output.grad.abs().sum(-1) > 0, labels != 1)
    assert model.encoder.subsampler.linear.weight.grad.abs().sum() > 0
    assert model.encoder_projection.weight.grad.abs().sum() > 0
    assert model.decoder.transformer_layers[0].self_attn.linear_query.weight.grad.abs().sum() > 0
    trainer.optim.step()

    # Leave one free decoding step after the forced prefix. Both clips predict "hello".
    with torch.no_grad():
        model.generator.bias[TOKENS.index("hello")] = 100
    inputs = []
    with model.tgt_emb.register_forward_pre_hook(lambda module, args: inputs.append(args[0])):
        stats = trainer.validate([(valid, 0)])
    assert torch.cat(inputs[1:], dim=1).tolist() == [prefix, prefix]
    assert stats.computed_metrics["WER"] == pytest.approx(100 / 3)
    assert model.decoder.cache_seqlens is None
    assert model.training and not model.decoder.transformer_layers[0].self_attn.fused_kvq
    trainer.model_saver.save(1)
    assert context.config.transforms_configs.huggingface_tokenize.path == str(tmp_path / "base/tokenizer.json")
    (tmp_path / "base").rename(tmp_path / "offline")
    for path in (tmp_path / "output", tmp_path / "output/step_1"):
        saved = get_metadata(str(path))["config"]
        assert saved.transforms_configs.huggingface_tokenize.path == str(path / "tokenizer.json")
        assert Path(saved.src_vocab).is_file()
        assert (path / "alignment_tokenizer/tokenizer.json").read_bytes() == (
            tmp_path / "offline/alignment_tokenizer/tokenizer.json"
        ).read_bytes()
    predict_config = PredictConfig(model_path=str(tmp_path / "output/step_1"), src="unused", compute_dtype="fp32")
    predictor = build_predictor(predict_config, device_id=-1)
    assert predictor._prefix == prefix
    torch.testing.assert_close(predictor.model.alignment_head.state_dict(), model.alignment_head.state_dict())


@pytest.mark.parametrize("samples", [319, 16001])
def test_reject_out_of_window_clip_before_iteration(job, tmp_path, samples):
    write_wav(tmp_path / "short.wav", torch.zeros(samples))
    with pytest.raises(ValueError, match=r"valid_audio_paths.txt:2: .*short.wav: expected 320 to 16000 samples"):
        batches(TrainingInitializer(job).initialize(), CorpusTask.VALID)


def test_preflight_checks_resampled_length(job, tmp_path):
    with wave.open(str(tmp_path / "short.wav"), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", ""))
        wav.writeframes(bytes(8100 * 2))
    with pytest.raises(ValueError, match=r"train_audio_paths.txt:2: .*short.wav: .*got 16200"):
        batches(TrainingInitializer(job).initialize())


def test_preflight_rejects_truncated_wav(job, tmp_path):
    clip = tmp_path / "short.wav"
    clip.write_bytes(clip.read_bytes()[:-1])
    with pytest.raises(ValueError, match=r"train_audio_paths.txt:2: .*short.wav: truncated WAV"):
        batches(TrainingInitializer(job).initialize())


@pytest.mark.parametrize(
    "text,reason",
    [
        ("", "plain text"),
        ("<eos>", "plain text"),
        ("<|bos|> hello", "plain text"),
        ("<|verbatim|> hello", "plain text"),
        ("hello " * 27, "context limit"),
    ],
)
def test_reject_incomplete_or_prefixed_transcripts(job, tmp_path, text, reason):
    (tmp_path / "train_transcripts.txt").write_text(f"hello\n{text}\n")
    with pytest.raises(ValueError, match=f"train_transcripts.txt:2: .*{reason}"):
        batches(TrainingInitializer(job).initialize())


def test_training_prompt_options(job):
    job.inference.language = "auto"
    job.inference.transcript_mode = "verbatim"
    context = TrainingInitializer(job).initialize()
    batch, _ = next(iter(batches(context)))
    assert batch["tgt"][0, :6].tolist() == [3, 4, 5, 6, 7, 10]
    context.config.inference.language = "fi"
    with pytest.raises(ValueError, match="Unsupported transcription language"):
        batches(context)
    context.config.training.zero_out_prompt_loss = True
    with pytest.raises(ValueError, match="zero_out_prompt_loss"):
        batches(context)


def test_frozen_conformer_preserves_batch_norm(job):
    config = job
    config.training.freeze_encoder = True
    context = TrainingInitializer(config).initialize()
    model = AudioEncoderDecoderModel.for_training(context.config.model, context.vocabs, config.training, device_id=-1)
    model.eval().train()
    norm = model.encoder.transformer_layers[0].conv.batch_norm
    assert not norm.training and not any(p.requires_grad for p in model.encoder.parameters())
    assert model.encoder_projection.weight.requires_grad
    before = norm.running_mean.clone()
    batch, _ = next(iter(batches(context)))
    model(batch["src"], batch["tgt"], batch["srclen"])
    torch.testing.assert_close(norm.running_mean, before)


def test_conformer_training_excludes_padding_from_batch_norm(job):
    from copy import deepcopy

    config = job
    context = TrainingInitializer(config).initialize()
    model = AudioEncoderDecoderModel.for_training(context.config.model, context.vocabs, config.training, device_id=-1)
    encoder = model.encoder
    padded = deepcopy(encoder)
    features = torch.randn(1, 16, 20)
    lengths = torch.tensor([20])
    encoder(features, lengths=lengths)
    padded(torch.nn.functional.pad(features, (0, 40)), lengths=lengths)
    norm = encoder.transformer_layers[0].conv.batch_norm
    other = padded.transformer_layers[0].conv.batch_norm
    torch.testing.assert_close(norm.running_mean, other.running_mean)
    torch.testing.assert_close(norm.running_var, other.running_var)
    # Two hops are a legal clip but yield only one frame after subsampling.
    single, _ = encoder(features[:, :, :3], lengths=torch.tensor([2]))
    assert torch.isfinite(single).all() and norm.num_batches_tracked.item() == 1


def test_audio_rejects_mismatched_files(job, tmp_path):
    (tmp_path / "train_transcripts.txt").write_text("hello\n")
    with pytest.raises(ValueError, match=r"train_audio_paths.txt.*2 lines.*train_transcripts.txt.*1 line"):
        batches(TrainingInitializer(job).initialize())


def test_audio_rejects_short_score_file(job, tmp_path):
    scores = tmp_path / "scores.txt"
    scores.write_text("1.0\n")
    job.data["train"].path_sco = str(scores)
    with pytest.raises(ValueError, match=r"train_audio_paths.txt.*2 lines.*scores.txt.*1 line"):
        batches(TrainingInitializer(job).initialize())


def test_audio_rejects_mismatched_tokenizer(job):
    context = TrainingInitializer(job).initialize()
    context.transforms["huggingface_tokenize"].tokenizer.add_tokens(["extra"])
    with pytest.raises(ValueError, match="target vocabulary"):
        batches(context)


def test_audio_rejects_tokenizer_truncation(job):
    job.transforms_configs.huggingface_tokenize.max_length = 1
    with pytest.raises(ValueError, match="truncation"):
        batches(TrainingInitializer(job).initialize())


def test_fleurs_writes_plain_aligned_pairs(tmp_path):
    from recipes.cohere_asr_v2.prepare_fleurs import write_split

    def row(text, length):
        return {"raw_transcription": text, "audio": {"array": torch.zeros(length), "sampling_rate": 16000}}

    rows = [row("", 1600), row("short", 319), row("long", 560001), row("Hello,\nworld!", 320), row("extra", 640)]
    write_split(rows, tmp_path, "train", limit=1)
    assert (tmp_path / "train_transcripts.txt").read_text() == "Hello, world!\n"
    path = (tmp_path / "train_audio_paths.txt").read_text().strip()
    with wave.open(path) as audio:
        assert (audio.getframerate(), audio.getnframes(), audio.getnchannels()) == (16000, 320, 1)
