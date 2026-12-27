"""Convert the official dual-rate Silero VAD v6.2 TorchScript archive to safetensors."""

import hashlib
from io import BytesIO
from pathlib import Path

import torch
from safetensors.torch import save_file

from eole.bin import BaseBin
from eole.modules.vad.silero import SileroVAD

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


class SileroConverter(BaseBin):
    @classmethod
    def add_args(cls, parser):
        parser.add_argument("--model", type=Path, required=True, help="Local Silero VAD v6.2.x silero_vad.jit")
        parser.add_argument("--output", type=Path, required=True, help="Destination .safetensors file for both rates")

    @classmethod
    def run(cls, args):
        if args.output.suffix != ".safetensors":
            raise ValueError("Expected a .safetensors output file.")
        archive = args.model.read_bytes()
        if hashlib.sha256(archive).hexdigest() != _SHA256:
            raise ValueError("Expected the official Silero VAD v6.2.x silero_vad.jit (SHA-256 mismatch).")
        source = torch.jit.load(BytesIO(archive), map_location="cpu")
        weights = _convert_weights(source._model.state_dict(), 16000)
        weights.update(_convert_weights(source._model_8k.state_dict(), 8000))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_file(weights, args.output)
