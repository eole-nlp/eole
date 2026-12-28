# Silero voice activity detection

Find speech in a recording without running a transcription model.

## Model and license

The Silero Team trained and released [Silero VAD v6.2.1](https://github.com/snakers4/silero-vad/tree/v6.2.1).
Eole converts the original weights to safetensors without retraining them.
The converted weights retain the [upstream MIT license](https://github.com/snakers4/silero-vad/blob/v6.2.1/LICENSE).
If you redistribute the weights, include the Silero Team's copyright notice
and the full license text.

## Use a converted model

For Whisper or Cohere Transcribe, add the [converted Silero checkpoint](https://huggingface.co/eole-nlp/silero-vad-v6.2-eole)
to your prediction YAML:

```yaml
vad:
  model_path: eole-nlp/silero-vad-v6.2-eole
  # revision: 8ca9a8963f6828647a990c6258787cfed74f47bf
vad_mode: segment
```

Eole downloads the detector on first use and reuses the [cached snapshot](../hf/README.md)
offline. `--check-config` defers Hub checks. To pin the detector independently
of the transcription model, set `vad.revision` to a full lowercase commit SHA.
`SileroVAD.from_file` accepts the same Hub ID and optional `revision` keyword.

## Convert once

To build a local checkpoint instead, run these commands from the Eole repository root with Eole installed.

```bash
curl -fL https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/src/silero_vad/data/silero_vad.jit \
  -o silero_vad.jit
eole convert silero --model silero_vad.jit --output ./silero-vad-v6.2-eole
```

The converter verifies the official archive's SHA-256 before loading TorchScript.
Tags v6.2 through v6.2.3 use the same file. PyTorch may warn about `torch.jit.load`
during this one-time conversion. The output directory contains:

- `config.json`: the `silero_vad` architecture, version, supported sample rates,
  window duration, hidden size and speech boundary defaults.
- `model.00.safetensors`: separate 8 kHz and 16 kHz networks. No vocabulary or
  tokenizer is needed.

Keep both files together. Pass the directory to `vad.model_path` or
`SileroVAD.from_file` without a revision. Existing local paths take precedence
over Hub IDs. Use `./` to make a relative path explicitly local.

## Detect speech

```python
from eole.inputters.audio_utils import load_audio
from eole.inputters.audio_vad import speech_chunks
from eole.modules.vad.silero import SileroVAD

vad = SileroVAD.from_file("./silero-vad-v6.2-eole", sample_rate=16000)
waveform = load_audio("recording.wav", sample_rate=vad.sample_rate)
for start, end in speech_chunks(waveform, vad):
    print(f"{start / vad.sample_rate:.3f}–{end / vad.sample_rate:.3f} s")
```

For example, the 11-second `samples/jfk.wav` from whisper.cpp at 16 kHz
produced four intervals on CPU: 0.322–2.270, 3.266–4.446, 5.378–7.678 and
8.162–10.622 seconds.

File decoding with `load_audio` requires `eole[audio]` and FFmpeg. If you already
have a 1-D floating-point mono tensor at the selected rate, pass it directly.
Inference uses PyTorch and safetensors, not TorchScript or the `silero-vad` package.

- `speech_chunks` returns `AudioChunk` intervals in **samples** on the original
  timeline. Slice with `waveform[start:end]`. Silence returns an empty list.
- The `inference` section of the detector's `config.json` supplies defaults:
  `threshold=0.5`, `min_speech_duration_ms=250`, `min_silence_duration_ms=100`
  and `speech_pad_ms=30`. Explicit `speech_chunks` arguments or `vad` settings
  in prediction override them. Only the application can select or enable the
  detector or set `max_merge_gap_ms` for ASR. Padding is clipped at
  recording boundaries and shared across short gaps. These are speech spans,
  not fixed-length ASR windows. [Whisper](../whisper/README.md#voice-activity-detection)
  and [Cohere Transcribe 2 and Nano](../cohere_asr_v2/README.md#voice-activity-detection)
  can use them to skip silent windows or decode bounded speech regions in `eole predict`.
- For scores instead, `vad.probabilities(waveform)` returns one probability per
  32 ms window (512 samples at 16 kHz, 256 at 8 kHz). Each recording starts
  with fresh state. A partial last window is zero-padded only for scoring.

## Check the conversion

With the development test dependencies installed, compare native CPU scores
at both rates with the original TorchScript model:

```bash
EOLE_TEST_SILERO_JIT="$PWD/silero_vad.jit" python -m pytest -q tests/test_silero_vad.py tests/test_audio_vad.py
```

Without `EOLE_TEST_SILERO_JIT` the tests use synthetic weights and skip the
checkpoint comparison. No tests download models.
