"""Offline Silero VAD coverage, plus an opt-in comparison with the official checkpoint."""

import os
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from eole.bin import get_command
from eole.bin.convert.convert_silero import _convert_weights
from eole.bin.main import build_parser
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


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "vad.safetensors"
    weights = _convert_weights(_source_weights(16000), 16000)
    weights.update(_convert_weights(_source_weights(8000), 8000))
    save_file(weights, path)
    return path


@pytest.mark.parametrize("rate,window,context", [(8000, 256, 32), (16000, 512, 64)])
def test_converted_model_context_recurrence_and_tail(checkpoint, rate, window, context):
    model = SileroVAD.from_file(checkpoint, rate)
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
def test_recording_blocks_match_streaming_across_boundaries(checkpoint, rate, monkeypatch):
    model = SileroVAD.from_file(checkpoint, rate)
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
def test_right_edge_reflects_the_zero_padded_window(checkpoint):
    model = SileroVAD.from_file(checkpoint)
    # Route the last sample of the last STFT frame through both strided convolutions.
    model.stft_basis.copy_(model.stft_basis.flip(-1))
    for conv in model.encoder[1:3]:
        conv.weight.copy_(conv.weight.roll(1, dims=-1))
    waveform = torch.zeros(448)
    waveform[-1] = 1
    assert model.probabilities(waveform).item() > 0.5
    assert model.probabilities(waveform[:-1]).item() == 0.5


@torch.inference_mode()
def test_streams_are_independent_and_accept_reused_input_buffers(checkpoint):
    model = SileroVAD.from_file(checkpoint)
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


def test_incomplete_checkpoint(tmp_path):
    weights = _source_weights(16000)
    del weights["decoder.rnn.bias_ih"]
    with pytest.raises(RuntimeError, match="rnn.bias_ih"):
        _convert_weights(weights, 16000)
    path = tmp_path / "vad.safetensors"
    save_file(_convert_weights(_source_weights(8000), 8000), path)
    with pytest.raises(RuntimeError, match="Missing key"):
        SileroVAD.from_file(path, 16000)


def test_converter_rejects_unknown_archives_before_deserialization(tmp_path, monkeypatch):
    source = tmp_path / "unknown.jit"
    source.write_bytes(b"unrecognized")
    output = tmp_path / "vad.safetensors"
    monkeypatch.setattr(torch.jit, "load", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="SHA-256"):
        _convert(source, output)
    assert not output.exists()


@pytest.mark.integration
def test_official_checkpoint(tmp_path):
    if not os.environ.get("EOLE_TEST_SILERO_JIT"):
        pytest.skip("Set EOLE_TEST_SILERO_JIT to the official v6.2.x silero_vad.jit")
    source = Path(os.environ["EOLE_TEST_SILERO_JIT"])
    output = tmp_path / "vad.safetensors"
    _convert(source, output)
    reference = torch.jit.load(str(source), map_location="cpu").eval()
    for rate, window in ((8000, 256), (16000, 512)):
        model = SileroVAD.from_file(output, rate)
        noise = torch.randn(10 * window + 13, generator=torch.Generator().manual_seed(7)) * 0.1
        for waveform in (noise, torch.zeros(window * 4)):
            reference.reset_states()
            padded = torch.nn.functional.pad(waveform, (0, -len(waveform) % window))
            expected = torch.cat([reference(x, rate) for x in padded.split(window)])
            torch.testing.assert_close(model.probabilities(waveform), expected.flatten())
