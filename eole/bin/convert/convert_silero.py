"""Convert the official dual-rate Silero VAD v6.2 TorchScript archive to an Eole checkpoint."""

import hashlib
from io import BytesIO
from pathlib import Path

import torch
from safetensors.torch import save_file

from eole.bin import BaseBin
from eole.config.vad import SileroCheckpointConfig
from eole.modules.vad.silero import SileroVAD

try:
    from torch.jit import load as _load_torchscript
except ImportError:
    # PyTorch 2.16 removed the public alias for the TorchScript loader.
    from torch.jit._serialization import load as _load_torchscript

# snakers4/silero-vad, tags v6.2 through v6.2.3, src/silero_vad/data/silero_vad.jit.
# TorchScript archives can execute code: verify the bytes before loading them.
_SHA256 = "e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720"


def _convert_weights(source, sample_rate):
    weights = {}
    for key, tensor in source.items():
        key = key.replace("stft.forward_basis_buffer", "stft_basis").replace(".reparam_conv.", ".")
        key = key.replace("decoder.decoder.2.", "output.")
        if key.startswith("decoder.rnn."):
            # The archive's LSTMCell is layer zero of the sequence LSTM.
            key = f"{key.removeprefix('decoder.')}_l0"
        weights[key] = tensor.contiguous()
    SileroVAD(sample_rate).load_state_dict(weights)
    return {f"{sample_rate}.{key}": tensor for key, tensor in weights.items()}


def _save_checkpoint(output: Path, weights):
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists() or any(output.glob("model.*.safetensors")):
        raise FileExistsError(f"Refusing to overwrite an existing checkpoint in {output}.")
    save_file(weights, output / "model.00.safetensors")
    config = SileroCheckpointConfig.v6_2()
    config_path.write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")


class SileroConverter(BaseBin):
    @classmethod
    def add_args(cls, parser):
        parser.add_argument("--model", type=Path, required=True, help="Local Silero VAD v6.2.x silero_vad.jit")
        parser.add_argument("--output", type=Path, required=True, help="Output directory for the converted model")

    @classmethod
    def run(cls, args):
        archive = args.model.read_bytes()
        if hashlib.sha256(archive).hexdigest() != _SHA256:
            raise ValueError("Expected the official Silero VAD v6.2.x silero_vad.jit (SHA-256 mismatch).")
        source = _load_torchscript(BytesIO(archive), map_location="cpu")
        weights = _convert_weights(source._model.state_dict(), 16000)
        weights.update(_convert_weights(source._model_8k.state_dict(), 8000))
        _save_checkpoint(args.output, weights)
