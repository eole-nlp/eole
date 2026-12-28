"""Offline Silero VAD coverage, plus an opt-in comparison with the official checkpoint."""

import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load, save_file

from eole.bin import get_command
from eole.bin.convert import convert_silero
from eole.bin.convert.convert_silero import _convert_weights
from eole.bin.main import build_parser
from eole.config.run import VADConfig
from eole.inputters.audio_vad import build_speech_detector, speech_chunks
from eole.models import hf_resolver
from eole.modules.vad.silero import SileroVAD


def _source_weights(rate):
    # Route the first STFT magnitude (the previous window's context) to one LSTM cell.
    n_fft = 256 if rate == 16000 else 128
    bins = n_fft // 2 + 1
    basis = torch.zeros(2 * bins, 1, n_fft)
    basis[0, 0, 0] = 3
    basis[bins, 0, 0] = 4
    weights = {"stft.forward_basis_buffer": basis}
    for i, (inputs, outputs) in enumerate(((bins, 128), (128, 64), (64, 64), (64, 128))):
        conv = torch.zeros(outputs, inputs, 3)
        conv[0, 0, 1] = 1
        weights[f"encoder.{i}.reparam_conv.weight"] = conv
        weights[f"encoder.{i}.reparam_conv.bias"] = torch.zeros(outputs)
    for name in ("ih", "hh"):
        weights[f"decoder.rnn.weight_{name}"] = torch.zeros(512, 128)
        weights[f"decoder.rnn.bias_{name}"] = torch.zeros(512)
    weights["decoder.rnn.weight_ih"][256, 0] = 1
    weights["decoder.decoder.2.weight"] = torch.zeros(1, 128, 1)
    weights["decoder.decoder.2.weight"][0, 0, 0] = 1
    weights["decoder.decoder.2.bias"] = torch.zeros(1)
    return weights


@pytest.mark.parametrize("rate,window,context", [(8000, 256, 32), (16000, 512, 64)])
def test_converted_model_context_recurrence_and_tail(package, rate, window, context):
    model = SileroVAD.from_file(package, rate)
    assert model.hop_length == window
    waveform = torch.zeros(2 * window + 1)
    waveform[window - context] = -0.2
    # Magnitude is 1 on window two only. Zero gate logits halve the cell and output.
    cell = torch.tensor(1.0).tanh() / 2
    expected = torch.stack([torch.tensor(0.0), cell, cell / 2]).tanh().div(2).sigmoid()
    torch.testing.assert_close(model.probabilities(waveform), expected)
    torch.testing.assert_close(model.probabilities(waveform[:window]), expected[:1])
    assert not model.training
    assert model.probabilities(waveform[:0]).shape == (0,)


@pytest.mark.parametrize("rate", [8000, 16000])
@torch.inference_mode()
def test_recording_blocks_match_streaming_across_boundaries(package, rate, monkeypatch):
    model = SileroVAD.from_file(package, rate)
    monkeypatch.setattr(model, "_WINDOWS_PER_BLOCK", 3)
    hop = model.window_size
    waveform = torch.randn(6 * hop + 1, generator=torch.Generator().manual_seed(17))
    state = None
    expected = []
    for window in torch.nn.functional.pad(waveform, (0, hop - 1)).split(hop):
        score, state = model(window.unsqueeze(0), state)
        expected.append(score)
    expected = torch.cat(expected)

    blocks = []
    model.rnn.register_forward_pre_hook(lambda module, args: blocks.append(args[0].shape[:2]))
    torch.testing.assert_close(model.probabilities(waveform), expected)
    assert blocks == [(1, 3), (1, 3), (1, 1)]
    torch.testing.assert_close(model.probabilities(waveform[:-1]), expected[:-1])


@torch.inference_mode()
def test_right_edge_reflects_the_zero_padded_window(package):
    model = SileroVAD.from_file(package)
    # Route the last sample of the last STFT frame through both strided convolutions.
    model.stft_basis.copy_(model.stft_basis.flip(-1))
    for conv in model.encoder[1:3]:
        conv.weight.copy_(conv.weight.roll(1, dims=-1))
    waveform = torch.zeros(448)
    waveform[-1] = 1
    assert model.probabilities(waveform).item() > 0.5
    assert model.probabilities(waveform[:-1]).item() == 0.5


@torch.inference_mode()
def test_streams_are_independent_and_accept_reused_input_buffers(package):
    model = SileroVAD.from_file(package)
    window = torch.ones(2, 512)
    window[1].zero_()
    _, state = model(window)
    context, (hidden, cell) = state
    assert context.shape == (2, model.context_size)
    assert hidden.shape == cell.shape == (2, 128)
    window.zero_()
    model(window)
    result, _ = model(window, state)
    assert result[0] > 0.5 and result[1] == 0.5


def test_invalid_audio():
    with pytest.raises(ValueError, match="sample rate"):
        SileroVAD(44100)
    model = SileroVAD()
    for invalid in (torch.zeros(1, 512), torch.zeros(512, dtype=torch.int16)):
        with pytest.raises(ValueError, match="mono floating-point"):
            model.probabilities(invalid)
    with pytest.raises(ValueError, match="512-sample"):
        model(torch.zeros(1, 256))


def _convert(path, output):
    command = get_command("convert", "silero")
    args = build_parser(command).parse_args(["convert", "silero", "--model", str(path), "--output", str(output)])
    command.load().run(args)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    path = tmp_path / "silero.jit"
    path.write_bytes(b"synthetic checkpoint")
    monkeypatch.setattr(convert_silero, "_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    source = Mock()
    source._model.state_dict.return_value = _source_weights(16000)
    source._model_8k.state_dict.return_value = _source_weights(8000)
    monkeypatch.setattr(convert_silero, "_load_torchscript", Mock(return_value=source))
    return path


@pytest.fixture
def package(archive, tmp_path):
    output = tmp_path / "models" / "silero-vad-v6.2-eole"
    _convert(archive, output)
    return output


def test_converter_writes_dual_rate_package(package):
    assert {p.name for p in package.iterdir()} == {"config.json", "model.00.safetensors"}
    config = json.loads((package / "config.json").read_text())
    assert config["model"] == dict(
        architecture="silero_vad", version="6.2", sample_rates=[8000, 16000], window_duration_ms=32, hidden_size=128
    )
    assert config["inference"] == dict(
        threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=100, speech_pad_ms=30
    )


@pytest.mark.parametrize("filename", ["config.json", "model.00.safetensors", "model.01.safetensors"])
def test_converter_preserves_existing_files(archive, tmp_path, filename):
    existing = tmp_path / filename
    existing.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        _convert(archive, tmp_path)
    assert existing.read_bytes() == b"original"


def test_detector_requires_checkpoint_directory(package):
    with pytest.raises(FileNotFoundError, match="checkpoint directory"):
        SileroVAD.from_file(package / "model.00.safetensors")


@pytest.fixture
def silero_hub(package, tmp_path, monkeypatch):
    files = [SimpleNamespace(rfilename=p.name) for p in package.iterdir()]
    info = Mock(return_value=SimpleNamespace(sha="a" * 40, siblings=files))

    def download(filename, local_dir, **kwargs):
        return copyfile(package / filename, Path(local_dir) / filename)

    def download_snapshot(allow_patterns, **kwargs):
        for filename in allow_patterns:
            download(filename, **kwargs)

    snapshot = Mock(side_effect=download_snapshot)
    monkeypatch.setattr(hf_resolver, "hf_cache_dir", lambda _: tmp_path / "cache")
    monkeypatch.setattr(hf_resolver, "model_info", info)
    monkeypatch.setattr(hf_resolver, "hf_hub_download", download)
    monkeypatch.setattr(hf_resolver, "snapshot_download", snapshot)
    return info, snapshot


def test_hub_detector_is_lazy_and_reuses_eole_snapshot(silero_hub):
    info, snapshot = silero_hub
    detect = build_speech_detector(VADConfig(model_path="org/speech"), 16000, token="token")
    info.assert_not_called()
    assert detect(torch.zeros(5120)) == [(0, 5120)]
    info.assert_called_once_with(repo_id="org/speech", token="token", revision=None)
    options = snapshot.call_args.kwargs
    assert options["revision"] == "a" * 40 and options["token"] == "token"
    assert options["allow_patterns"] == ["config.json", "model.00.safetensors"]

    info.side_effect = OSError("offline")
    assert hf_resolver.resolve_preconverted_eole_hf_repo("org/speech") == options["local_dir"]
    assert SileroVAD.from_file("org/speech", 8000).sample_rate == 8000
    assert SileroVAD.from_file("org/speech", revision="a" * 40).sample_rate == 16000
    assert info.call_count == snapshot.call_count == 1
    with pytest.raises(RuntimeError, match="org/speech.*No cached"):
        SileroVAD.from_file("org/speech", revision="b" * 40)
    assert info.call_args.kwargs["revision"] == "b" * 40


@pytest.mark.parametrize("model", [dict(architecture="whisper"), dict(architecture="silero_vad", version="7.0")])
def test_hub_detector_requires_a_valid_silero_package(silero_hub, package, model):
    _, snapshot = silero_hub
    (package / "config.json").write_text(json.dumps(dict(model=model)))
    with pytest.raises(ValueError, match="Invalid Eole config.json.*org/silero"):
        SileroVAD.from_file("org/silero")
    snapshot.assert_not_called()


@pytest.mark.parametrize("split", [False, True])
def test_hub_detector_loads_and_reuses_eole_shards(silero_hub, package, split):
    info, snapshot = silero_hub
    first = package / "model.00.safetensors"
    second = package / "model.01.safetensors"
    if split:
        tensors = list(load(first.read_bytes()).items())
        save_file(dict(tensors[::2]), first)
        save_file(dict(tensors[1::2]), second)
    else:
        first.rename(second)
    info.return_value.siblings = [SimpleNamespace(rfilename=p.name) for p in package.iterdir()]

    for rate in (16000, 8000):
        model = SileroVAD.from_file("org/speech", rate)
        torch.testing.assert_close(model.probabilities(torch.zeros(model.window_size)), torch.tensor([0.5]))
        info.side_effect = OSError("offline")
    assert info.call_count == snapshot.call_count == 1


def test_hub_detector_rejects_incomplete_snapshot(silero_hub):
    _, snapshot = silero_hub
    snapshot.side_effect = None
    with pytest.raises(RuntimeError, match="Incomplete"):
        SileroVAD.from_file("org/silero")


def test_local_detector_paths_do_not_contact_hub(silero_hub, package, tmp_path, monkeypatch):
    info, _ = silero_hub
    monkeypatch.chdir(tmp_path)
    SileroVAD.from_file(str(package.relative_to(tmp_path)))
    for path in ("./org/silero", Path("org/silero")):
        with pytest.raises(FileNotFoundError, match="vad.model_path"):
            SileroVAD.from_file(path)
    info.assert_not_called()


def test_detector_reads_config_on_first_use(tmp_path, archive):
    directory = tmp_path / "vad"
    detect = build_speech_detector(VADConfig(model_path=str(directory)), 16000)
    _convert(archive, directory)
    assert detect(torch.zeros(5120)) == [(0, 5120)]


def test_explicit_settings_override_only_their_package_defaults(package):
    path = package / "config.json"
    config = json.loads(path.read_text())
    config["inference"] = dict(threshold=0.9, min_speech_duration_ms=0)
    path.write_text(json.dumps(config))

    # Synthetic weights score silence at 0.5. Explicitly setting the built-in
    # threshold must override 0.9 without resetting the packaged minimum duration.
    waveform = torch.zeros(512)
    model = SileroVAD.from_file(package)
    assert not speech_chunks(waveform, model)
    assert speech_chunks(waveform, model, threshold=0.5) == [(0, 512)]
    assert not speech_chunks(waveform, model, threshold=0.5, min_speech_duration_ms=250)

    detect = build_speech_detector(VADConfig(model_path=str(package)), 16000)
    explicit = build_speech_detector(VADConfig(model_path=str(package), threshold=0.5), 16000)
    assert not detect(torch.zeros(5120))
    assert explicit(waveform) == [(0, 512)]
    assert not detect(waveform)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("model", "architecture", "whisper"),
        ("model", "version", "7.0"),
        ("model", "sample_rates", [16000]),
        ("model", "window_duration_ms", 16),
        ("model", "hidden_size", 64),
        ("inference", "threshold", 0),
        ("inference", "vad_mode", "segment"),
        ("inference", "model_path", "./other"),
    ],
)
def test_invalid_package_metadata(package, section, key, value):
    path = package / "config.json"
    config = json.loads(path.read_text())
    config[section][key] = value
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=key):
        SileroVAD.from_file(package)


def test_incomplete_checkpoint(package):
    weights = _source_weights(16000)
    del weights["decoder.rnn.bias_ih"]
    with pytest.raises(RuntimeError, match="rnn.bias_ih"):
        _convert_weights(weights, 16000)
    save_file(_convert_weights(_source_weights(8000), 8000), package / "model.00.safetensors")
    with pytest.raises(RuntimeError, match="Missing key"):
        SileroVAD.from_file(package, 16000)


def test_converter_rejects_unknown_archives_before_deserialization(tmp_path, monkeypatch):
    source = tmp_path / "unknown.jit"
    source.write_bytes(b"unrecognized")
    output = tmp_path / "silero-vad-v6.2-eole"
    monkeypatch.setattr(convert_silero, "_load_torchscript", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="SHA-256"):
        _convert(source, output)
    assert not output.exists()


@pytest.mark.integration
def test_official_checkpoint(tmp_path):
    if not os.environ.get("EOLE_TEST_SILERO_JIT"):
        pytest.skip("Set EOLE_TEST_SILERO_JIT to the official v6.2.x silero_vad.jit")
    source = Path(os.environ["EOLE_TEST_SILERO_JIT"])
    output = tmp_path / "silero-vad-v6.2-eole"
    _convert(source, output)
    reference = convert_silero._load_torchscript(str(source), map_location="cpu").eval()
    for rate, window in ((8000, 256), (16000, 512)):
        model = SileroVAD.from_file(output, rate)
        noise = torch.randn(10 * window + 13, generator=torch.Generator().manual_seed(7)) * 0.1
        for waveform in (noise, torch.zeros(window * 4)):
            reference.reset_states()
            padded = torch.nn.functional.pad(waveform, (0, -len(waveform) % window))
            expected = torch.cat([reference(x, rate) for x in padded.split(window)])
            torch.testing.assert_close(model.probabilities(waveform), expected.flatten())
