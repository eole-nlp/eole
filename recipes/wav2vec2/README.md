# Wav2Vec2

Eole's `wav2vec2` architecture takes mono waveforms, not mel features or
text tokens. The encoder returns contextual speech features. A character CTC
head adds greedy transcription, word timestamps and forced alignment. Neither
Transformers nor TorchAudio is required at runtime. File and encoded audio
decoding use TorchCodec and FFmpeg.

## Convert and transcribe

Choose a checkpoint for the spoken language. These examples use English
LibriSpeech and French VoxPopuli respectively:

```bash
eole convert HF --model_dir facebook/wav2vec2-base-960h \
  --revision 22aad52d435eb6dbaf354bdad9b0da84ce7d6156 \
  --output ./wav2vec2-en --check-tensors

eole convert HF --model_dir facebook/wav2vec2-base-10k-voxpopuli-ft-fr \
  --revision e6d7b145359a2a07df759369aea64307f4f6031a \
  --output ./wav2vec2-fr --check-tensors
```

```bash
# One recording path per line.
printf '%s\n' /path/to/recording.wav > audio.txt
eole predict --model_path ./wav2vec2-en --src audio.txt --output captions.jsonl \
  --timestamps both --compute_dtype fp32
```

`--model_path` also accepts the original HF model ID or a local HF directory.
Keep `config.json`, `preprocessor_config.json`, `tokenizer_config.json`,
`vocab.json`, any `special_tokens_map.json` and the weights together.
Use a separate output directory when converting: Eole's `vocab.json` is not
in the HF format. Add `--gpu_ranks 0` for CUDA. Use FP32 for comparisons;
lower precision can change the transcript.

- `timestamps: none` (default) gives plain text. `word` gives a JSON array of
  words. `segment` gives one interval from the first to the last emitted word,
  or an empty array. `both` includes `text`, `segments`, `words` and `meta`.
- Times are in seconds from the beginning of the recording. Word spans cover
  CTC emissions, not necessarily the full spoken sounds. The score is the
  mean log probability of the greedy frame path, including blanks.
- The checkpoint determines the language and case. `language` only labels the
  output. Decoding is greedy (`beam_size: 1`) without prompts, translation,
  a language model or VAD.

## Extract contextual features

For a converted checkpoint, load the model directly without a predictor:

```python
import torch
from eole.config.run import PredictConfig
from eole.inputters.audio_utils import load_audio
from eole.models import Wav2Vec2Model

config = PredictConfig(model_path="./wav2vec2-en", src="unused", compute_dtype="fp32")
model, _, architecture = Wav2Vec2Model.for_inference(config, device_id=-1)  # CPU
waveform = load_audio("recording.wav", sample_rate=architecture.encoder.sample_rate)
with torch.inference_mode():
    features = model(waveform[None]).dec_out  # [batch, frames, hidden]
    logits = model.ctc_head(features)         # [batch, frames, labels]
```

`model.emissions(waveforms)` returns logits directly. Pass a floating-point
`[batch, samples]` tensor of equal-length, unpadded clips on the model device.
Padding changes the group normalization statistics. The prediction engine
processes different lengths separately. Direct model calls encode the whole
input at once, so use short clips for feature extraction.

## Align an existing transcript

Pass the spoken text, not a translation. `align_audio` runs the acoustic
model without first transcribing the recording. Use a file path or a mono
floating-point tensor at the checkpoint sample rate.

```python
from pathlib import Path
from eole.config.run import PredictConfig
from eole.inference_engine import InferenceEnginePY

engine = InferenceEnginePY(PredictConfig(model_path="./wav2vec2-en", src="unused"))
try:
    text = Path("corrected.txt").read_text(encoding="utf-8")
    result = engine.align_audio("recording.wav", text)
    for word in result["words"]:
        print(word["start"], word["end"], word["text"])
    if result["alignment_error"]:
        print(result["alignment_error"], result["unaligned_words"])
finally:
    engine.terminate()
```

Alignment preserves the supplied text and word spelling. Matching uses Unicode
normalization and the vocabulary's case. Standalone punctuation is skipped.
Spell out numbers if the vocabulary has no digits. Unsupported words and
infeasible paths are reported in `unaligned_words` with zero-based word
indices, not assigned interpolated times. Forced alignment assumes the script
matches the speech; a feasible path does not establish that it does.

The example models need 400 samples for the first frame and advance 320
samples per frame at 16 kHz: one second gives 49 frames on a 20 ms grid.
For long recordings, transcription and alignment keep 30 seconds of frames
per window with up to two seconds of extra context on each side. Overlap is
removed before CTC collapse or alignment. Windowed features can differ from
a single full-recording pass.

Use this converted model as `alignment.model_path` in a
[Whisper](../whisper/README.md#choose-a-separate-word-aligner) or
[Cohere](../cohere_asr_v2/README.md#timestamps) prediction recipe. Conversely,
set `alignment.model_path` to a converted Cohere checkpoint to time Wav2Vec2's
transcript with Cohere. Without that setting, Wav2Vec2 uses its own CTC grid.

## Checkpoint scope

The encoder can also be used independently to extract speech features.
Transcription and alignment require a CTC head. Hugging Face import currently
supports Base-style `Wav2Vec2ForCTC` checkpoints for inference only.
