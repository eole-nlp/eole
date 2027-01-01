# Transcription, generation and scoring in Python

Replace the example paths with converted Eole checkpoints. Each context keeps one model
loaded across calls and releases it on exit. Finish one call or close its stream before
starting another. CPU is the default. Use `device="cuda"` for one GPU.

## From speech to translated subtitles

```python
from eole import TranscriptionPipeline, TranslationPipeline
from eole.api import translate_subtitles

with TranscriptionPipeline(model="models/whisper") as asr:
    transcript = asr.transcribe("talk.wav", language="en", timestamps="both")
    print(transcript.text, transcript.words)
    print(transcript.to_vtt())

with TranslationPipeline(model="models/translator") as translator:
    srt = translate_subtitles(translator, transcript.segments, target_lang="French")
```

Use `transcribe_batch(["first.wav", "second.wav"])` for multiple recordings.
Inputs can also be mono floating-point tensors at the checkpoint sample rate.
The default `timestamps="none"` returns text. Choose `segment`, `word` or `both` for
timings in absolute seconds. Subtitle export with `to_srt()`, `to_vtt()` or
`translate_subtitles` requires nonempty, nonoverlapping segments.

Whisper supports `task="translate"` and decoder prompts. Cohere Transcribe supports
clean transcripts. Wav2Vec2 requires greedy decoding and does not support VAD.
For an existing transcript, use `asr.align("talk.wav", text)` with Wav2Vec2,
Cohere with alignment support, or a configured external aligner. Check
`alignment_error` and `unaligned_words` before using the word times.
Alignment requires one process.

## Generate from prompts or messages

```python
from eole import GenerationPipeline

with GenerationPipeline("models/lm", max_tokens=128, batch_size=4) as lm:
    for row in lm.generate_batch(["Once upon a time", "The capital of Italy is"]):
        print(row.text, row.prompt_tokens, row.completion_tokens, row.finish_reason)
    print(lm.generate("Title ideas for a book on birds", temperature=0.8, top_p=0.9).text)
    messages = [{"role": "user", "content": "Name three birds."}]
    for chunk in lm.stream_chat(messages, stop=["<end>"]):
        print(chunk, end="", flush=True)
```

Use a decoder-only text model. `chat` and `stream_chat` use the checkpoint's chat
template. `generate` and `stream` accept raw text. Decoding defaults to greedy.
A call can lower the constructor's token limit. Each result reports `length` for a
token cutoff or `stop` for EOS or a matched stop string. Counts include prompt
special tokens and exclude generated EOS. Nonstreaming stop strings trim the
displayed text after decoding, so completion counts can include hidden tokens.

For multi-GPU batches, pass `devices=[0, 1]` inside a Python main guard.
Transcription and generation support data parallelism. Generation also accepts
`parallel_mode="tensor_parallel"` for compatible models. Streaming requires one process.

## Score existing translations

```python
from eole import ScoringPipeline

with ScoringPipeline("models/comet-kiwi", metric="EOLE-COMET-KIWI") as scorer:
    result = scorer.score("Hello", "Bonjour")
    print(result.score, result.higher_is_better)
    rows = scorer.score_batch(["Hello", "Bye"], ["Bonjour", "Au revoir"])
```

Use a matching native scorer on CPU or one GPU. For `EOLE-COMET` (default) and
`EOLE-METRICX`, supply a third argument with the reference or list of references.
Omit it for `EOLE-COMET-KIWI` and `EOLE-METRICX-QE`. For `EOLE-XCOMET`, follow the
checkpoint's reference requirements. MetricX favors lower scores. COMET favors higher scores.
