# Changelog

## Unreleased

### Upgrading from 0.7.5

Use `from eole import TrainingPipeline, TranslationPipeline` for the public
workflows. Import `translate_subtitles` and `TranslatedDocument` from `eole.api`.
The CPU quickstart now checks that the installed package reproduces 0.7.5
translations and resumes the saved optimizer at the next step. Exact resume
recognizes the previous settings fingerprint when the new attention and
logit options retain their neutral defaults. Changed training settings
still require a compatible resume mode.

### Breaking Python import changes

Update imports using the table below. All paths are relative to the `eole` package.

| Former module | Replacement |
| --- | --- |
| `inference_engine` | `predict.engine` for InferenceEngine and InferenceEnginePY, `predict.ct2_engine` for InferenceEngineCT2 |
| `server.continuous` | `predict.continuous_service` |
| `trainer` | `training.trainer` |
| `inputters.inputter` | `data.vocab` for `build_vocab`, `data.vocab_io` for serialization |
| `inputters.dynamic_iterator` | `data.batching` |
| `inputters.audio_*` or `data.audio_*` | `data.audio.chunking`, `data.audio.corpus`, `data.audio.utils`, `data.audio.vad` |
| `predict.audio_*` | `predict.audio.predictor`, `predict.audio.settings`, `predict.audio.timestamps` |
| `predict.transcription`, `predict.wav2vec2` | `predict.audio.transcription`, `predict.audio.wav2vec2` |
| Other `inputters.*` modules | `data.*` with the same module name |
| `bin.convert.convert_HF` helper imports | `models.hf_checkpoint` for downloads, `models.hf_config` for config, `models.hf_tokenizer_assets` for tokenizer checks, `data.vocab_io` for SentencePiece vocabulary |
| `bin.convert.compressed_tensors` | `models.hf_compressed_checkpoint` for readers and repacking, `models.hf_config` for validation and modelopt_fp8_targets |
| `modules.gdn.gated_delta_net` | `modules.gdn.layer` for GatedDeltaNet, `modules.gdn.kernels` for kernels, `modules.gdn.gdn_ab` for projections |
| `utils.cnn_factory` | `modules.legacy.cnn_factory` |
| `utils.comet_scorer` | `scorers.comet_inputs` |
| `utils.earlystopping` | `training.earlystopping` |
| `utils.generate_utils` | `predict.generate_utils` |
| `utils.inference_backends` | `predict.backends` |
| `utils.loss` | `training.loss` |
| `utils.optimizers` | `training.optimizers` |
| `utils.scorer` or `scorers.common` | `scorers.model_scorer` |
| `predict.encoder.Encoder` or `predict.Encoder` | `predict.encoder_predictor.EncoderPredictor` or `predict.EncoderPredictor` |
| `utils.scoring_utils` | `training.validation` |
| `utils.statistics` | `training.statistics` |
| `utils.report_manager` | `training.reporting` |
| `utils.attention_entropy` | `training.attention_entropy` |
| `utils.rl_loss` | `training.rl_loss` |
| `utils.alignment` | `data.alignment` |
| `utils.chat_template` | `data.chat_template` |
| `utils.messages` | `data.messages` |
| `utils.documents` | `data.documents` |
| `utils.sentencepiece_model_pb2` | `data.sentencepiece_model_pb2` |
| `utils.metricx_scorer` | `scorers.metricx_inputs` |
| `utils.decoder_graph` | `decoders.decoder_graph` |
| `utils.request_cache` | `predict.request_cache` |
| `utils.verifier_cache` | `predict.speculation.verifier_cache` |
| `predict.speculative_sampling` | `predict.speculation.sampling` |
| `predict.continuous_mtp` | `predict.speculation.continuous_mtp` |
| `predict.continuous_dflash2` | `predict.speculation.continuous_dflash2` |
| `modules.speculation.dflash2_graph` | `predict.speculation.dflash2_graph` |
| `modules.speculation.dspark_graph` | `predict.speculation.dspark_graph` |
| `utils.tensor_parallel` | `utils.distributed` |
| `utils.misc` device and autocast helpers | `utils.device` |
| `utils.misc.RandomShuffler` | `data.shuffling.RandomShuffler` |
| `utils.misc.report_matrix` | `predict.inference.report_matrix` |

The unused helpers `utils.misc.fn_args` and `utils.misc.check_model_config` were removed.
Use `utils.misc` for `set_random_seed` and `utils.device` for `use_gpu`.

Import `Optimizer` and `MultipleOptimizer` from `eole.training.optimizers` and
`EarlyStopping` and `scorers_from_config` from `eole.training.earlystopping` directly.
The `eole.utils` package no longer re-exports helpers. Import `Statistics` from
`eole.training.statistics` and `build_report_manager` from `eole.training.reporting`.

## 0.7.5

### Upgrading from 0.7.4

- **Check your PyTorch version.** Eole now requires `>=2.15.0,<2.17`.
  Upgrade 2.14.x before installing. The [prebuilt CUDA wheel](README.md#from-a-wheel)
  targets PyTorch 2.15.0, CUDA 13.2 and Python 3.12. For a different stack,
  build the extension from source. Install `eole[fla]` for Gated DeltaNet GPU
  kernels. This extra and `eole[all]` include `fla-core==0.6.2`.
- **Separate training and inference compilation.** Training now rejects
  `EOLE_TORCH_COMPILE=1` because it enables inference-only operators. Unset it
  or set it to `0` before starting Python. To compile the training model,
  set `training.torch_compile: true` in your configuration.
- **Choose how to resume.** By default, `pipeline.resume(path)` and
  `training.train_from` restore the optimizer and automatically resume
  [indexed local text](recipes/wmt17/README.md#resume-an-indexed-run).
  A single training rank can use any fixed number of loader workers with one
  line-based parallel or decoder-only corpus. Older unindexed checkpoints
  restart data iteration. Use `resume_mode: restart` to force this behavior.
  For [packed pretraining](recipes/fineweb-edu-and-more/README.md),
  keep the old `step_N.stream.json` beside its step directory. New checkpoints
  store versioned `recovery.json` inside the directory. Keep it private because
  it can contain buffered training tokens.
- **Check optimizer settings.** The [WMT17 recipes](recipes/wmt17/README.md)
  now use Muon. Set `training.optim: adamw` to reproduce the previous recipe
  choice. When switching optimizers from a checkpoint, use `reset_optim: all`.
  To keep moments and the AMP scaler for the same optimizer while starting a
  new schedule with new settings, use `reset_optim: keep_states`.
- **Expect different updates when clipping multiple groups.** After AMP
  unscaling, `max_grad_norm` now limits the combined norm across all groups.
  This affects Muon with AdamW and mixed SparseAdam runs. A value of `0`
  still disables clipping.
- **Review validation dashboards.** Eole weights objective metrics by their
  contributing examples or tokens. Policy training reports loss and
  throughput. Use teacher-forced validation for perplexity.

### Training and recovery

- For indexed text, keep the same worker count. Each worker resumes from
  its saved bucket and skips consumed minibatches. Prefetched batches do
  not advance the saved position.
- To require exact recovery on supported runs, use `pipeline.resume(path, mode="exact")`
  or set `training.train_from` to the step directory with `reset_optim: none`
  and `resume_mode: exact` under `training`. Keep inputs, tokenizer, model
  settings and hardware unchanged. Exact recovery requires deterministic
  kernels and excludes unindexed dynamic iterators, separate rollout replicas,
  LoRA and weight averaging.
- For [decoder SFT, REINFORCE and GRPO](recipes/rl/README.md#exact-recovery-for-decoder-conversations),
  use a single training worker and enable `training.rl_ordered_stream: true`
  from the start. Use local JSONL,
  sentence batches and only `sft_tokenize`. For GRPO, save at collection
  boundaries by choosing a save interval divisible by `rl_updates_per_group`.
  Keep a boundary checkpoint if the final step falls mid-collection.
  GRPO now reports applied and skipped updates separately from schedule steps.
- [DPO](recipes/rl/README.md) can resume at the next unseen pair and checks
  the data, tokenizer and frozen reference against the checkpoint. To enable
  best-checkpoint selection, supply validation pairs and positive
  `early_stopping` patience. Eole minimizes `dpo_loss` by default, or maximizes
  `preference_accuracy` or `reward_margin`. Keep the prior best step directory
  when resuming. In Python, `best_checkpoint` and `checkpoint` identify the
  best and final steps respectively.
- [Muon](recipes/wmt17/muon.md) updates hidden matrices while AdamW handles
  embeddings, output projections, biases and normalization parameters.
  Pure BF16 and FP16 training uses compensated Muon updates. FP32 and AMP
  use native PyTorch Muon.

### Prediction, audio and model loading

- Served `sft_tokenize` conversations now use the training prompt format.
  Supply structured messages ending in a user turn. Hugging Face chat
  templates handle generation blocks and default tool selection. Decoder
  training and evaluation also check token IDs and reward context limits.
- [Wav2Vec2](recipes/wav2vec2/README.md) supports speech feature extraction,
  greedy CTC transcription, word timestamps and forced alignment. Set
  [`alignment.model_path`](recipes/whisper/README.md#choose-a-separate-word-aligner)
  to time words with a separate model while keeping Whisper's transcript.
- [Fine-tune Cohere Transcribe 2 and Nano](recipes/cohere_asr_v2/README.md#fine-tune-on-paired-audio-and-text)
  on paired audio and text. Training excludes prompt tokens from the loss
  and supports validation by word error rate.
- [Dictate in Chat and Translate](recipes/ui/README.md#dictation-in-chat-and-translate)
  with a local speech model. Open the UI on localhost or HTTPS to use the microphone.
- [Whisper](recipes/whisper/README.md) and [Cohere Transcribe](recipes/cohere_asr_v2/README.md)
  support [Silero voice activity detection](recipes/silero_vad/README.md).
  Set `vad.model_path` to a converted checkpoint directory or Hub ID.
  Choose `vad_mode: chunk_skip` to skip silent windows or `vad_mode: segment`
  to decode speech regions. The default is off. If you used the development
  converter that produced a single file, reconvert into a new directory.
- [Hub resolution](recipes/hf/README.md#troubleshooting-hub-resolution)
  distinguishes access, revision, download and cache failures. Check the
  reported ID and revision before retrying. Silero, COMET and MetricX reject
  incompatible architectures before downloading weights.

### Benchmarks

- Compare [Muon and AdamW on WMT17](recipes/wmt17/muon.md) after 50,000 steps.
- The [COMET-26 results](recipes/scoring/comet26/RESULTS.md) now include a
  WMT22 reproduction, WMT26 model selection and MetricX benchmarks.

### Python imports and release checks

- Existing public utility imports remain available. The
  [architecture guide](docs/ARCHITECTURE.md#where-does-a-new-feature-go)
  lists the new locations. Use `eole.training` for optimizers, losses, early stopping and validation,
  `eole.predict` for generation and backend setup, and `eole.scorers` for
  shared scoring helpers.
- Publication now checks offline post-training, Gemma 3 conversion and
  configured GPU jobs. The installed CUDA wheel test covers Marlin, FLA
  and a short SFT run.

[Full changelog](https://github.com/eole-nlp/eole/compare/0.7.4...0.7.5)

## 0.7.4

### Upgrading from 0.7.3

- Decoder-only training with `normalization: tokens` now counts every
  non-padding target in the shifted labels, including the first prediction
  and EOS when supervised. This changes gradient scaling, especially on
  short sequences. Continuing a 0.7.3 run can change its training trajectory.
  The legacy `zero_out_prompt_loss` path is unchanged.
- Decoder-only REINFORCE is available again. Use `sft_tokenize` with
  `loss_on: completion`. Both REINFORCE and GRPO reject truncated reward
  references. Leave room for the entire answer and EOS in `max_length`
  and `max_completion_length`.
- Use one training process for post-training. Keep `early_stopping: 0`
  for DPO. Its pair-level validation metrics cannot drive token-based
  early stopping. For GRPO, save at rollout group boundaries because
  resume collects fresh samples.

### Training and evaluation

- [Pretrain a 350M hybrid decoder](recipes/fineweb-edu-and-more/README.md)
  on packed data, restore stream and RNG state across shards and measure
  perplexity on named validation sets. The first set drives early stopping.
- [Select supervised tokens](recipes/fineweb-edu-and-more/SFT.md) across
  full conversations, assistant turns or just the final completion.
- [Score completions and train decoder policies](recipes/rl/README.md)
  with offline DPO, REINFORCE, GRPO or online filtered SFT. Cached rollouts
  batch prompts of equal length. GRPO skips Adam updates on batches with
  no advantage and no KL or supervised term while advancing the schedule.
- CUDA RMSNorm preserves gradients during evaluation-mode rescoring.
  [Benchmark training](benchmarks/training/README.md) with throughput,
  peak memory and checkpoint save and restore times.

### Checkpoint conversion

- Gemma 3 conversion and direct loading recognize vision weights stored
  under either `vision_tower.` or `vision_tower.vision_model.`. Reconvert
  affected checkpoints from the original weights if strict loading reports
  missing encoder tensors.

### Experiments

- Compare supervised and verifier-based training on
  [arithmetic](recipes/rl/MATH_DEMO.md), [meeting scheduling](recipes/rl/scheduling/README.md),
  [GSM8K and SVAMP](recipes/rl/gsm/README.md) and [Countdown](recipes/rl/countdown/FINAL.md).
  Gold SFT led on greedy GSM8K accuracy. In the final Countdown comparison,
  GRPO beat online filtered SFT by 6.53 percentage points on average.

[Full changelog](https://github.com/eole-nlp/eole/compare/0.7.3...0.7.4)

## 0.7.3

### Upgrading from 0.7.2

- Full checkpoints now include frozen weights, so saves can grow when you
  freeze layers. LoRA adapter-only saves are unchanged.
- Strict loading reports missing required tensors and unexpected keys across
  all shards. If an older checkpoint omitted frozen weights, restore those
  tensors from the exact base checkpoint used for training before resuming.
  Keep the trained tensors from your fine-tune and verify the reconstructed
  checkpoint with strict loading. Passing `strict=False` to the loader skips
  key checks but cannot recover missing weights.
- [REINFORCE](recipes/rl/README.md) now rejects decoder-only models before
  training. Earlier runs could compute gradients from incorrectly aligned
  token probabilities without the original prompt. Encoder-decoder REINFORCE
  and supervised decoder-only training are unaffected.

### Python API

- Use [TranslationPipeline](recipes/translation/python.md) for batch and
  document translation, quality estimation and timed subtitles. Translation
  supports data and tensor parallelism across GPUs.
- Use [TrainingPipeline](recipes/wmt17/python.md) to start or resume training
  and receive progress updates from local or distributed workers.

### Training

- Fixed RMSNorm initialization, estimator selection, SparseAdam parameter
  selection for tied embeddings, CUDA gradient handling and MoE optimizer
  bindings. OpenNMT config conversion now validates the generated YAML.
- Distributed training synchronizes gradients even when ranks use different
  experts. It preserves mixed gradient dtypes and reports worker failures.
  Distributed gradient synchronization rejects sparse gradients.

### Inference and serving

- Predictions and scores retain input order across variable-size buckets and
  distributed workers. Reusing an engine after scoring, cancellation or an error
  no longer leaks request overrides into subsequent predictions.
- [Configure traffic limits, timeouts and metrics](recipes/server/operations.md).
  Native inference preserves model defaults when requests omit decoding options.
- Gated DeltaNet multi-token verification follows single-token rounding more
  closely. The [Qwen3.8 parity benchmark](benchmarks/parity/RESULTS.md#qwen38-mtp)
  matched greedy token IDs on eight prompts. Some log probabilities still differ.

### Installation and documentation

- `eole[all]` now includes every optional dependency group. Use individual
  extras for a smaller installation.
- Work through the [annotated Transformer and Eole courses](docs/courses/README.md)
  with executable examples and links to the implementation.

[Full changelog](https://github.com/eole-nlp/eole/compare/0.7.2...0.7.3)

## 0.7.2

### Speech recognition

- [Cohere Transcribe 2 and Nano](recipes/cohere_asr_v2/README.md) now support
  batched transcription and native word timestamps. You can also
  [align an existing transcript](recipes/cohere_asr_v2/README.md#align-an-existing-transcript)
  and choose CTC-only timing with `refine_word_timestamps=False`. Reconvert
  older text-only checkpoints to include the alignment heads and tokenizer.
- [Whisper](recipes/whisper/README.md#batching-audio-files) can decode several
  files together for plain text or segment timestamps. Each clip now gets
  independent mel normalization. Conversion preserves tied embeddings.
- Whisper skips redundant warmup, avoids unnecessary attention masks and
  limits the decoder KV cache to the learned position range. The
  [audio benchmark](benchmarks/audio/README.md) compares four engines and
  reports throughput, memory use and word error rate for Whisper small,
  medium and large-v3 against CTranslate2.

### CPU inference

- For eager FP32 prediction, try `--cpu_backend onednn --compute_dtype fp32`
  with no GPU ranks. This optional backend uses the system oneDNN shared
  library for dense linear projections. PyTorch remains the default. See
  [setup and Gemma 3 1B measurements](benchmarks/genai/README.md#use-onednn-in-eole).

### Training and checkpoints

- Set `adjust_corpus_weights: true` under `training` to target the configured corpus
  mix after transforms and score filtering. By default, weights still apply
  before filtering.
- A blank guided alignment line now keeps the translation pair in training
  without contributing to the alignment loss.
- Compiled training preserves original parameter names so checkpoints can
  be loaded without `torch.compile`.
- Training stages checkpoint files together and publishes them through a
  single `latest` link where symlinks are available. Root filenames and
  `step_N` paths remain available. Existing step directories are protected
  from overwrite. Failed saves restore live parameters after EMA swaps.

### Model downloads and serving

- Pre-converted Hub snapshots require a complete, readable shard inventory.
  Older caches may need a fresh download. Prediction, HF conversion and
  serving accept a full commit SHA. See the [pinning guide](recipes/hf/README.md#pin-a-checkpoint).
- Standard batched serving now queues at most 32 waiting requests per model
  by default. Set [max_pending](recipes/server/README.md#limit-pending-requests)
  to tune the limit. Clients should back off after HTTP 429.

### Installation

- The CUDA installation command from `eole doctor` now downloads the GitHub
  wheel index to a local HTML file before passing it to pip.
- Eole now accepts SentencePiece 0.2.3 and Trackio 0.47.x.

[Full changelog](https://github.com/eole-nlp/eole/compare/0.7.1...0.7.2)

## 0.7.1

### Breaking: the default pip install is lean

`pip install eole` now installs only what the core toolkit needs to train on
local corpora, predict, convert checkpoints, and serve. Dependencies that were
already imported lazily moved behind extras, and every optional feature now
raises an `ImportError` naming the extra that provides it:

| Extra | Restores |
|---|---|
| `eole[train]` | `datasets` (Hugging Face corpora) and `tensorboard` (training logs) |
| `eole[transforms]` | `spacy`, `pyahocorasick`, `fasttext`, `rapidfuzz` — the terminology, inline tags, clean language-id, and fuzzymatch transforms |
| `eole[ct2]` | `ctranslate2` — the CTranslate2 inference backend |
| `eole[audio]` | `torchcodec` — speech input |
| `eole[all]` | all of the above in one command |

`pandas` moved to `requirements.opt.txt` (it serves the MMLU tool and the
`wiki_103` and `fineweb10B` parse scripts, which already document it), and
`six` is no longer installed (its single use in `embeddings_to_torch` was
inlined). The `protobuf` pin widened from `==7.36.2` to `>=7.36.2,<8`. To keep
the pre-0.7.1 behavior, install with `python -m pip install "eole[all]"`.

### Translation and evaluation

- Rerank n-best translations during file prediction with batched quality
  estimation. See the [scoring recipe](recipes/scoring/README.md) for the
  reranking configuration and candidate output format.
- Convert [TranslateGemma 4B](recipes/translategemma/README.md) for text
  translation and compare greedy decoding with Transformers.
- Fixed NLLB tokenization and encoder-decoder positions to match Transformers.
  The [NLLB recipe](recipes/nllb/README.md) includes a parity check.
- Validation scoring now respects `max_length_ratio`.
- Added [translation benchmarks](benchmarks/translation/README.md) for
  throughput and quality across inference engines and [scoring benchmarks](benchmarks/scoring/README.md)
  comparing native COMET and MetricX with their upstream implementations.
- Fused Marlin alignment for up to eight decode routes.

### Prebuilt CUDA wheels

Each release now publishes a prebuilt CUDA wheel next to the pure-Python
PyPI wheel, for the Docker default PyTorch / CUDA combination (2.15.0 /
CUDA 13.2, Python 3.12) and the seven Docker architectures (SM 8.0 through
SM 12.0). The wheel carries the compiled `eole._ops` extension, pins its
torch line, and installs with the `wheel-index.html` find-links page
attached to each release. The new
[Build CUDA Wheels](.github/workflows/build_wheels.yml) workflow cross-compiles
GPU-less inside the published base image, verifies the embedded
architectures and metadata, optionally validates the wheel on the
self-hosted GPU runner (`EOLE_GPU_CI`), and passes the wheel to the publishing workflow on release.
The release version check in `release.yml` now executes `setup.py` with a
captured `setup()` call instead of parsing its AST, because the wheel
variants compute a local version tag.

The wheel workflow is split along its permission boundary: `build_wheels.yml`
keeps the read-only build and GPU validation so any caller can reuse it, and
the new `publish_wheels.yml` carries the release-only write steps, called by
`release.yml` with `contents: write`. A new
[weekly workflow](.github/workflows/weekly.yml) rebuilds the CUDA wheel from
`main` — workflow artifacts act as the dev channel, releases stay the only
find-links channel — and runs the CPU test suite at both ends of the declared
torch window (2.14.1 and the 2.15.x upper bound, asserted after all
dependencies install), so the `torch < 2.16` pin is backed by weekly
evidence.

### Diagnostics

- New `eole doctor` command reports the installed variant, the torch/CUDA
  build and visible devices, the compiled-kernel and dynamic-quantization
  availability, and the optional backends by actually importing them. On a
  GPU machine without the kernels it prints the exact prebuilt-wheel command,
  with `--require cuda|marlin|int8` flags for deployment validation, and it
  exits non-zero only when the environment visibly cannot run the quantized
  routes or when a requested capability is unmet.

### Testing

- The WMT17 CPU quickstart smoke is now a pytest journey
  (`tests/test_quickstart.py`) instead of two hand-written shell blocks: it
  learns the recipe BPE codes, builds the vocabulary, trains the 600-step
  tiny transformer, predicts and scores with sacrebleu, and asserts the
  output line count plus a BLEU floor. The whole journey runs in seconds on
  the bundled corpus, so it is part of the regular CPU suite; the
  minimal-install CI job runs the same test against the lean core install,
  and the GPU suite skips it via the new `cpu_journey` marker.
- The hand-written training blocks of the PR workflow are now a pytest
  journey matrix (`tests/test_training_journeys.py`) instead of eleven
  sequential shell steps: a session fixture builds the shared vocabulary
  once, and tiny 10-step trainings cover the RNN (plain, with validation,
  with coverage attention), the transformer with the alignment loss, all
  four position encodings (sinusoidal interleaved, relative, rotary, alibi)
  with BLEU/TER validation scoring, decoder-only language modelling, the
  `n_sample` transform-dump mode, and `train_from` resumes with a grown
  vocabulary (`update_vocab`, asserted against the checkpoint's own
  `vocab.json`). Each journey asserts its checkpoint, and the tensorboard
  and validation-dump artifacts it asks for. The subprocess helpers the
  journeys share live in `tests/journey_utils.py`.
- Removed `tests/pull_request_check.sh`, the unreferenced local copy of the
  same heritage blocks: it ran `unittest discover` (which no longer collects
  the pytest-style suite) and plain `flake8` (ignoring the pyproject config).
  `bash tests/check.sh` remains the single contributor check and is what CI
  runs.
- The hand-written prediction blocks of the PR workflow are now prediction
  journeys (`tests/test_prediction_journeys.py`): greedy and ensemble RNN
  translation, beam search and near-zero-temperature sampling that
  reproduce their reference corpus exactly, and decoder-only generation
  (beam, sampling, nucleus and multi-beam sampling) compared against the
  golden files, which stay per torch major version for the sampling
  variants. The journeys assert hypothesis line counts where no golden
  exists, which the shell steps never checked.
- The last hand-written shell steps of the PR workflow (the
  `embeddings_to_torch` and `extract_embeddings` tools) are now tool
  journeys (`tests/test_tools_journeys.py`): the converted glove tensors
  must hold one vector row per vocabulary token with the matched vectors
  in them, and the extracted embedding dumps one line per vocabulary
  token. The workflow's test job is now `bash tests/check.sh` alone: every
  heritage shell block has become a pytest journey.
- `tests/test_inference_engines.py` is now a pytest module instead of the
  argparse script the workflow invoked three times: the py engine
  (decoder-only and encoder-decoder) and the ctranslate2 engine each
  generate through both the file and the list entry points, asserting one
  `n_best`-sized prediction with finite scores per input sentence, and
  checking the output file written by the file entry point (which the default config
  would otherwise drop in the working directory).
- Fixed the transformed-sample dump filenames of `train`/`build_vocab` in
  `n_sample` mode: on Python 3.11+ the `str`-enum formatting change made
  them `<corpus>.CorpusName.SAMPLE.src` instead of `<corpus>.sample.src`
  (exposed by the new sample-dump journey).

[Full changelog](https://github.com/eole-nlp/eole/compare/0.7.0...0.7.1)

## 0.7.0

### Getting started

- Redesigned the [documentation](https://eole-nlp.github.io/eole/) around user workflows. Refreshed concepts, FAQs, and the generated API reference, with clearer paths for CPU and NVIDIA inference, the local workspace, RunPod, and contributors. ([#577](https://github.com/eole-nlp/eole/pull/577), [#580](https://github.com/eole-nlp/eole/pull/580), [#596](https://github.com/eole-nlp/eole/pull/596), [#597](https://github.com/eole-nlp/eole/pull/597))
- Added offline configuration checks for `eole predict` and `eole serve`, validated nested recipe configs, and added a CPU quickstart and an HTTP chat smoke test. ([#578](https://github.com/eole-nlp/eole/pull/578), [#581](https://github.com/eole-nlp/eole/pull/581), [#582](https://github.com/eole-nlp/eole/pull/582), [#594](https://github.com/eole-nlp/eole/pull/594), [#595](https://github.com/eole-nlp/eole/pull/595))

### Models, serving, and evaluation

- Added [Qwen4 NVFP4 text conversion and inference](recipes/qwen4/README.md) and [Inkling 2 Mini text, vision, and DSpark inference](recipes/inkling2/README.md). ([#531](https://github.com/eole-nlp/eole/pull/531), [#542](https://github.com/eole-nlp/eole/pull/542))
- Added native YAML-driven [COMET-26 adaptation and scoring](recipes/scoring/comet26/README.md), with published checkpoints including [XCOMET-XXL WMT26](https://huggingface.co/eole-nlp/xcomet26-xxl-eole-fp16) and pinned native scoring smoke tests. ([#541](https://github.com/eole-nlp/eole/pull/541), [#584](https://github.com/eole-nlp/eole/pull/584))
- Exposed server readiness separately from liveness, fixed unknown-model responses on native routes, and published a tuned Codex serving profile with prefix-reuse measurements. ([#529](https://github.com/eole-nlp/eole/pull/529), [#530](https://github.com/eole-nlp/eole/pull/530), [#590](https://github.com/eole-nlp/eole/pull/590), [#592](https://github.com/eole-nlp/eole/pull/592))
- Made the pinned DFlash2 comparison reproducible from archived results and added interleaved process repeats with min, median, and max throughput. ([#593](https://github.com/eole-nlp/eole/pull/593), [#598](https://github.com/eole-nlp/eole/pull/598), [#599](https://github.com/eole-nlp/eole/pull/599))

### Reliability and development

- Hardened config parsing, added deterministic Triton kernel parity coverage, and fixed GDN gate-softplus and resident FP16 MoE activation dispatch. CUDA preflight tolerates unavailable probes, and the Inductor cache defaults to a persistent cache location. ([#539](https://github.com/eole-nlp/eole/pull/539), [#573](https://github.com/eole-nlp/eole/pull/573), [#600](https://github.com/eole-nlp/eole/pull/600), [#601](https://github.com/eole-nlp/eole/pull/601), [#602](https://github.com/eole-nlp/eole/pull/602), [#604](https://github.com/eole-nlp/eole/pull/604))
- Documented the architecture and reorganized internal module imports, CLI registration, model conversion and checkpoint loading, and server handlers. Downstream code importing internal modules should consult the [architecture map](docs/ARCHITECTURE.md) for the new locations. ([#533](https://github.com/eole-nlp/eole/pull/533), [#544](https://github.com/eole-nlp/eole/pull/544), [#545](https://github.com/eole-nlp/eole/pull/545), [#552](https://github.com/eole-nlp/eole/pull/552), [#555](https://github.com/eole-nlp/eole/pull/555), [#588](https://github.com/eole-nlp/eole/pull/588))
- Added pinned checkpoint conversion and generation smoke tests and reproducible fork GPU validation. Patched `cross-spawn` and `websocket-driver` in the documentation build. ([#583](https://github.com/eole-nlp/eole/pull/583), [#589](https://github.com/eole-nlp/eole/pull/589), [#605](https://github.com/eole-nlp/eole/pull/605))

Build the full Eole and RunPod images from the same `0.7.0` release commit.
After GPU validation, update the existing public RunPod template using the
[publishing checklist](recipes/runpod/MAINTAINERS.md#publish-a-release).

[Full changelog](https://github.com/eole-nlp/eole/compare/0.6.8...0.7.0)

## 0.6.8

* Add continuous batching for the OpenAI Responses API with greedy, MTP and DFlash2 modes, batched DFlash2 drafting and reusable prompt prefixes ([#517](https://github.com/eole-nlp/eole/pull/517), [#519](https://github.com/eole-nlp/eole/pull/519), [#520](https://github.com/eole-nlp/eole/pull/520), [#521](https://github.com/eole-nlp/eole/pull/521), [#523](https://github.com/eole-nlp/eole/pull/523)).
* Add opt-in FP8 KV storage to standalone inference and continuous serving, with optional per-layer scales and a calibration recipe ([#524](https://github.com/eole-nlp/eole/pull/524)).
* Support NVFP4 and mixed NVFP4/FP8 checkpoints on SM120, with FlashInfer NVFP4 and CUDA W8A8 or Marlin W8A16 FP8 projections ([#514](https://github.com/eole-nlp/eole/pull/514)).
* Add CPU INT8 MoE expert execution and adaptive GPU expert caching for floating-point and GPTQ INT4 checkpoints. Add runtime INT8 decoder projections and improve GDN and hybrid decoder execution ([#506](https://github.com/eole-nlp/eole/pull/506)–[#510](https://github.com/eole-nlp/eole/pull/510), [#512](https://github.com/eole-nlp/eole/pull/512), [#513](https://github.com/eole-nlp/eole/pull/513)).
* Support non-power-of-two DFlash2 block sizes and cancel generation when streaming clients disconnect ([#505](https://github.com/eole-nlp/eole/pull/505), [#518](https://github.com/eole-nlp/eole/pull/518)).
* Refresh the recipe index and Qwen examples, consolidate the WMT tutorial, and retire the standalone Gradio apps and EuroLLM recipe. Use the local workspace for translation with Hunyuan-MT ([#525](https://github.com/eole-nlp/eole/pull/525), [#526](https://github.com/eole-nlp/eole/pull/526)).
* Support PyTorch >= 2.14.1 and < 2.16. Docker defaults to PyTorch 2.15.0 with CUDA 13.2.1, Triton 3.9.x and FlashInfer 0.7.5.post1 ([#504](https://github.com/eole-nlp/eole/pull/504)).

Build the full Eole and RunPod images from the same release commit. After GPU
validation, update the existing public template to `eole-runpod:0.6.8` using the
[publishing checklist](https://github.com/eole-nlp/eole/blob/0.6.8/recipes/runpod/MAINTAINERS.md#publish-068).

[Full changelog](https://github.com/eole-nlp/eole/compare/0.6.7...0.6.8)

## 0.6.7

* Align server startup preparation with the workspace default. A compatible configured DFlash2 drafter and its precision are selected before preload/warmup, so the first default Chat request reuses the prepared engine instead of unloading MTP and compiling a second verifier ([#501](https://github.com/eole-nlp/eole/pull/501)).
* Preserve native startup settings when the drafter is missing or incompatible, validate token/ngram constraints before enabling DFlash2, and retain explicit later Off/MTP/precision switches ([#501](https://github.com/eole-nlp/eole/pull/501)).

With `preload: true` and `warmup: true`, preparation finishes before server
readiness. Later mode/precision changes or new input shapes may still require
additional preparation. This correction needs a rebuilt full Eole image; updating
only the RunPod wrapper does not apply it.

Build both images from the **same `0.6.7` release commit**, validate on a GPU,
then update the public RunPod template to `eole-runpod:0.6.7`. See the
[publishing checklist](recipes/runpod/MAINTAINERS.md).

**Full Changelog**: https://github.com/eole-nlp/eole/compare/0.6.6...0.6.7

## 0.6.6

* Add DFlash2 speculative decoding for Qwen3.8-27B, including a fixed-cache drafter CUDA graph, packed projections and optional INT8 drafter quantization ([#497](https://github.com/eole-nlp/eole/pull/497)).
* Add workspace Off/MTP/DFlash2 selection with separate drafter/head precision, validated and recoverable model reloads, truthful speculation metrics, and ordinary-decoding fallback for Creative/image requests ([#498](https://github.com/eole-nlp/eole/pull/498)).
* Open generation settings by default, prefer available DFlash2 with INT8 packed projections, and raise the Chat output allowance to 16,384 tokens. Add code/English/translation benchmark comparisons across six profiles, configurable repeats/output caps, discarded warmups and JSON reports ([#499](https://github.com/eole-nlp/eole/pull/499)).
* Prepare a pinned, SHA256-verified DFlash2 drafter during RunPod deployment, sharing one cached copy between INT4/BF16 targets with storage accounting and resumable transfers. Clarify local Docker and drafter installation instructions ([#498](https://github.com/eole-nlp/eole/pull/498)).

DFlash2 currently supports single-GPU, batch-one, text-only greedy decoding with
BF16 activations. Quantized heads/projections can change outputs and acceptance;
benchmark rates depend on workload, settings and hardware.

Publish both Docker images from the **same `0.6.6` release commit**, validate on
a GPU, then update the existing public RunPod template to `eole-runpod:0.6.6`.
Publishing the Python release does not build images or update that live template.
See the [publishing checklist](recipes/runpod/MAINTAINERS.md).

**Full Changelog**: https://github.com/eole-nlp/eole/compare/0.6.5...0.6.6

## 0.6.5

* Add target sampling with greedy MTP proposals, presence/frequency penalties and reproducible sampling fixtures ([#479](https://github.com/eole-nlp/eole/pull/479)).
* Add opt-in INT8/INT4 vocabulary-head quantization and a native/INT8/INT4 selector in the workspace; Qwen showcase templates default to INT4 heads ([#481](https://github.com/eole-nlp/eole/pull/481), [#492](https://github.com/eole-nlp/eole/pull/492)).
* Improve Marlin register budgets and launch scheduling, packed MLP/GDN projections, and GDN A/B inference kernels ([#485](https://github.com/eole-nlp/eole/pull/485), [#487](https://github.com/eole-nlp/eole/pull/487), [#490](https://github.com/eole-nlp/eole/pull/490)).
* Avoid unintended FP64 arithmetic in compiled FLA recurrence, fix FP16 attention overflow, pass the requested autocast dtype, and correct relative-position KV-cache handling ([#488](https://github.com/eole-nlp/eole/pull/488), [#486](https://github.com/eole-nlp/eole/pull/486), [#480](https://github.com/eole-nlp/eole/pull/480), [#483](https://github.com/eole-nlp/eole/pull/483)).
* Prepare Qwen inference at server startup and persist compatible locally compiled MTP verifiers. Separate lazy prefill initialization from step-0 timing while preserving sampling RNG ([#475](https://github.com/eole-nlp/eole/pull/475), [#493](https://github.com/eole-nlp/eole/pull/493)).
* Bundle Ampere–Blackwell Eole CUDA ops in Docker/RunPod, download pinned pre-converted showcase checkpoints, and validate persistent storage before preparation ([#470](https://github.com/eole-nlp/eole/pull/470), [#473](https://github.com/eole-nlp/eole/pull/473), [#474](https://github.com/eole-nlp/eole/pull/474)).
* Require PyTorch >= 2.14.1 and < 2.15; Docker uses CUDA 13.2.1, Triton 3.8.0 and fla-core 0.6.0. Remove deprecated TorchScript activation decoration ([#493](https://github.com/eole-nlp/eole/pull/493)).
* Include CUDA build sources in source distributions, verify workspace assets before PyPI publication, and check that numbered RunPod releases use the matching Eole source and image.

Publish the Eole and RunPod images from the **same `0.6.5` release commit**, then
update the existing public deployment template to `eole-runpod:0.6.5` after GPU
validation. A GitHub release publishes the Python package/docs; Docker builds
are separate manual workflows. See the [publishing checklist](recipes/runpod/MAINTAINERS.md).

**Full Changelog**: https://github.com/eole-nlp/eole/compare/0.6.4...0.6.5

## 0.6.4

* Add an authenticated RunPod workspace with automatic preparation of Qwen3.8-27B, Hy-MT2-7B and DeepSeek-OCR, single-model GPU switching, persistent caches, and INT4/BF16 Qwen selection ([#469](https://github.com/eole-nlp/eole/pull/469)).
* Add a public deployment template/button and a separate RunPod image built from the matching release image, with browser sign-in, signed sessions and streamed HTTPS proxying ([#469](https://github.com/eole-nlp/eole/pull/469)).
* Fix DeepSeek-OCR conversion producing zero-width CLIP attention heads; affected converted checkpoints need reconversion. The RunPod launcher invalidates affected OCR conversion caches ([#469](https://github.com/eole-nlp/eole/pull/469)).
* Import PyTorch before checking Eole's CUDA extension so its shared libraries are available ([#469](https://github.com/eole-nlp/eole/pull/469)).

Build the Eole and RunPod Docker images from the merged `0.6.4` release tag so
both include these fixes. Docker images are published separately from Python
releases; see the [Docker guide](docs/docker.md) and
[RunPod publishing guide](recipes/runpod/MAINTAINERS.md).

**Full Changelog**: https://github.com/eole-nlp/eole/compare/0.6.3...0.6.4

## 0.6.3

* Add a bundled local browser workspace with streaming Chat, inference metrics, and image attachments ([#458](https://github.com/eole-nlp/eole/pull/458), [#464](https://github.com/eole-nlp/eole/pull/464)).
* Add translation with Hy-MT2, terminology/context controls and structured document/subtitle workflows; add PDF/image OCR with DeepSeek-OCR and HunyuanOCR; coordinate model selection/loading across workspaces ([#461](https://github.com/eole-nlp/eole/pull/461), [#462](https://github.com/eole-nlp/eole/pull/462), [#463](https://github.com/eole-nlp/eole/pull/463)).
* Add a Knowledge (RAG) workspace for local document indexing, retrieval and answers with sources, including GPU/CPU embedding selection ([#465](https://github.com/eole-nlp/eole/pull/465)).
* Add the stateless Responses API and Codex CLI/Linux app recipe; improve OpenAI tool calls, Anthropic system messages, context handling and streaming failure recovery. Separate serving runtime and API protocols into `eole.server` ([#446](https://github.com/eole-nlp/eole/pull/446), [#447](https://github.com/eole-nlp/eole/pull/447), [#448](https://github.com/eole-nlp/eole/pull/448), [#449](https://github.com/eole-nlp/eole/pull/449), [#450](https://github.com/eole-nlp/eole/pull/450)).
* Support packed Marlin KVQ projections, packed INT4 tensor-parallel loading and extension builds targeting all visible GPU architectures ([#451](https://github.com/eole-nlp/eole/pull/451), [#454](https://github.com/eole-nlp/eole/pull/454)).
* Add bound CUDA graph replay for decoder and MTP verification, optimize small GDN control projections, stabilize Triton cache selection and fix compiled warmup and decode throughput timing ([#453](https://github.com/eole-nlp/eole/pull/453), [#455](https://github.com/eole-nlp/eole/pull/455), [#456](https://github.com/eole-nlp/eole/pull/456), [#457](https://github.com/eole-nlp/eole/pull/457)).
* Initialize Inductor CUDA graph state in inference worker threads after model switches, fixing compiled OCR/workspace requests ([#466](https://github.com/eole-nlp/eole/pull/466)).
* Improve vocabulary file parsing diagnostics ([#370](https://github.com/eole-nlp/eole/pull/370)).
* Support PyTorch >= 2.10 and < 2.15. Refresh Docker to PyTorch 2.14.1 / CUDA 13.2 with patched nvcc, current workspace dependencies, FFmpeg, explicit image publishing, source-aware tags and a GPU-container kernel build helper ([#467](https://github.com/eole-nlp/eole/pull/467)).

Qwen MTP remains limited to single-sequence greedy text requests; exact token
parity with ordinary greedy decoding is not guaranteed. Compiled inference
requires compatible GPU kernels. Docker images are published separately from
Python releases; run `eole-build-kernels` inside a GPU container before using
Eole's CUDA/Marlin extension. The current image workflow builds x86-64 images;
Grace ARM systems require separate ARM64 packaging and validation. See the
[Docker guide](docs/docker.md) for build and publishing instructions.

**Full Changelog**: https://github.com/eole-nlp/eole/compare/0.6.2...0.6.3

## 0.6.2

* Fix Qwen HF RoPE conversion to preserve split-half coordinate pairing ([#441](https://github.com/eole-nlp/eole/pull/441)).
* Support symmetric grouped compressed-tensors INT4 checkpoints, including RedHatAI/Qwen3.8-27B-INT4. Preserve mixed floating-point/quantized decoder and MTP modules, unify module selection with exact paths and globs, keep source weight downloads in the HF cache, and summarize quantization logs ([#442](https://github.com/eole-nlp/eole/pull/442)).
* Fix Qwen GGUF decoder/MTP separation, trailing-head tensor mapping, RoPE pairing, and chat tokenization. Reconstruct an HF tokenizer from supported GGUF metadata while preserving special-token IDs and Qwen BOS/EOS/padding settings ([#443](https://github.com/eole-nlp/eole/pull/443)).
* Support the out-of-tree vLLM GGUF plugin alongside the legacy backend, and report actual backend import failures ([#444](https://github.com/eole-nlp/eole/pull/444)).
* Add a YAML-driven LiveCodeBench generation and evaluation recipe; recommend the RedHat INT4 checkpoint in Qwen examples while retaining historical Frozenlock measurements ([#437](https://github.com/eole-nlp/eole/pull/437), [#442](https://github.com/eole-nlp/eole/pull/442)).
* Allocate decoder KV caches with local tensor-parallel head counts ([#435](https://github.com/eole-nlp/eole/pull/435)).
* Extend Trackio experiment tracking with monitoring and artifact support ([#409](https://github.com/eole-nlp/eole/pull/409)).
* Refresh runtime and documentation dependencies, including a Docutils pin compatible with Sphinx ([#439](https://github.com/eole-nlp/eole/pull/439), [#440](https://github.com/eole-nlp/eole/pull/440)).

Compressed-tensors support is limited to symmetric static grouped W4A16 exports
with group sizes 32, 64, or 128. Source FP8 KV-cache scales are not applied.
Recent vLLM versions require the separate GGUF plugin built against the installed
PyTorch. Qwen MTP inference remains limited to single-sequence greedy text requests;
exact greedy parity is not established. FP32 normalization is unchanged.
Existing Qwen conversions affected by the RoPE or GGUF tokenizer bugs should be
reconverted; updating Eole does not rewrite saved model artifacts.

**Full Changelog**: https://github.com/eole-nlp/eole/compare/0.6.1...0.6.2

## 0.6.1

* Add native MTP training heads and Qwen3.8-27B speculative greedy inference ([#407](https://github.com/eole-nlp/eole/pull/407), [#412](https://github.com/eole-nlp/eole/pull/412)).
* Add REINFORCE fine-tuning with scorer rewards and an optional reference-model KL penalty ([#400](https://github.com/eole-nlp/eole/pull/400)), following RL training extension points and generation utilities ([#389](https://github.com/eole-nlp/eole/pull/389)).
* Add opt-in periodic device cache clearing during training ([#402](https://github.com/eole-nlp/eole/pull/402)).
* Fix reference-optional XCOMET prediction scoring ([#399](https://github.com/eole-nlp/eole/pull/399)) and remove the nonexistent `prepare_transforms` export ([#411](https://github.com/eole-nlp/eole/pull/411)).
* Keep server context limits stable across generation budgets and preserve declared numeric, boolean, and container tool argument types in Qwen XML tool calls ([#413](https://github.com/eole-nlp/eole/pull/413)).
* Revamp the README and recipe index; add YAML-based Qwen3.8/MTP validation and Claude Code endpoint recipes ([#413](https://github.com/eole-nlp/eole/pull/413)).
* Refresh installation prerequisites, CUDA kernel build instructions, Docker usage, quickstart, FAQs, and generated API references; validate the complete documentation website in CI ([#414](https://github.com/eole-nlp/eole/pull/414)).
* Refresh dependencies, the documentation lockfile, and Python CI configuration ([#403](https://github.com/eole-nlp/eole/pull/403), [#404](https://github.com/eole-nlp/eole/pull/404), [#406](https://github.com/eole-nlp/eole/pull/406)).

Qwen3.8 MTP inference currently supports single-sequence greedy text requests.
Exact token parity with ordinary greedy decoding remains unresolved for the
validated INT4/BF16 checkpoint. Vision-language fine-tuning loads MTP heads but
does not implement their auxiliary loss. See the
[Qwen3.8 recipe](recipes/qwen38/README.md) for details. DPO, GRPO, and PPO remain
planned; this release implements REINFORCE.

Release images contain the source at their release; the published 0.6.0 Docker
image does not include these changes. See the [Docker guide](docs/docker.md) to
build an image from the current checkout.

**Full Changelog**: https://github.com/eole-nlp/eole/compare/0.6.0...0.6.1

## 0.6.0

* missing files by @vince62s in https://github.com/eole-nlp/eole/pull/395
* Add MetricX scoring, scorer-based early stopping, and external scorers by @dameikle in https://github.com/eole-nlp/eole/pull/393
* Replace torchaudio audio preprocessing with torchcodec and pure torch mel by @dameikle in https://github.com/eole-nlp/eole/pull/397

## 0.5.3

* Support MoE Marlin fused cuda kernel by @vince62s in https://github.com/eole-nlp/eole/pull/348
* update docusaurus by @vince62s in https://github.com/eole-nlp/eole/pull/350
* Self contained Marlin kernel (do not depend on gptqmodel) by @vince62s in https://github.com/eole-nlp/eole/pull/352
* split fused_moe_int4 into triton and marlin by @vince62s in https://github.com/eole-nlp/eole/pull/353
* fix compile bug with marlin kernel by @vince62s in https://github.com/eole-nlp/eole/pull/356
* Fix AudioPredictor missing streamer parameter by @dameikle in https://github.com/eole-nlp/eole/pull/355
* fix bug default sliding window should be 0 not 4096 at conversion by @vince62s in https://github.com/eole-nlp/eole/pull/357
* Support anthropic like api + Claude Code by @vince62s in https://github.com/eole-nlp/eole/pull/354
* fix sliding attention - add chunked prefill + chunk cache by @vince62s in https://github.com/eole-nlp/eole/pull/340
* Add autocast support for MPS by @dameikle in https://github.com/eole-nlp/eole/pull/365
* Fix id_tokenization check to scan all transforms by @yjymosheng in https://github.com/eole-nlp/eole/pull/364
* "-gpu" flag doesn't exist; it should be "-gpu_ranks" by @Geremia in https://github.com/eole-nlp/eole/pull/363
* Move LoRa embedding validation to config layer by @yjymosheng in https://github.com/eole-nlp/eole/pull/367
* convert_HF.py: add --check-tensors and --config-only flags by @vince62s in https://github.com/eole-nlp/eole/pull/361
* Enable runnning inference directly on supported HF models by @vince62s in https://github.com/eole-nlp/eole/pull/374
* fix pydantic and doc stuff by @vince62s in https://github.com/eole-nlp/eole/pull/383
* Add trackio experiment tracking as an optional logging backend by @dameikle in https://github.com/eole-nlp/eole/pull/385
* Add Gemma4 support by @vince62s in https://github.com/eole-nlp/eole/pull/382
* Add native COMET/KIWI scoring with encoder scorer models by @dameikle in https://github.com/eole-nlp/eole/pull/390

## New Contributors
* @Geremia made their first contribution in https://github.com/eole-nlp/eole/pull/363


## 0.5.2

* Support Qwen3.5-27B/9B/4B/2B/0.8B by @vince62s in https://github.com/eole-nlp/eole/pull/329
* Add Whisper speech-to-text model support with HF conversion, timestamp-seeking, and word-level timestamps by @dameikle in https://github.com/eole-nlp/eole/pull/328
* Make triton fused_moe import optional so MoE module loads on platforms without triton (e.g. macOS) by @dameikle in https://github.com/eole-nlp/eole/pull/332
* Support Intel/autoround - gptqmodel by @vince62s in https://github.com/eole-nlp/eole/pull/331
* Add streamer by @vince62s in https://github.com/eole-nlp/eole/pull/333
* Support gguf conversion and inference by @vince62s in https://github.com/eole-nlp/eole/pull/334
* fix #327 (large model saving) by @vince62s in https://github.com/eole-nlp/eole/pull/335
* fix lora tensor_parallel training by @vince62s in https://github.com/eole-nlp/eole/pull/336
* fix #223 by @vince62s in https://github.com/eole-nlp/eole/pull/337
* Support Comet scorer by @vince62s in https://github.com/eole-nlp/eole/pull/338
* fix #107 by @vince62s in https://github.com/eole-nlp/eole/pull/339
* fix #312 by @vince62s in https://github.com/eole-nlp/eole/pull/341
* add scorer chrF/chrF++ by @yjymosheng in https://github.com/eole-nlp/eole/pull/297
* LM scoring / Perplexity  by @vince62s in https://github.com/eole-nlp/eole/pull/342
* few fixes by @vince62s in https://github.com/eole-nlp/eole/pull/343
* docs update by @vince62s in https://github.com/eole-nlp/eole/pull/344
* yarn.lock renewal by @vince62s in https://github.com/eole-nlp/eole/pull/345

## New Contributors
* @yjymosheng made their first contribution in https://github.com/eole-nlp/eole/pull/297

## 0.5.1

* stupid bug by @vince62s in https://github.com/eole-nlp/eole/pull/321
* Add a static batch size decoding to optimize torch compile usage by @vince62s in https://github.com/eole-nlp/eole/pull/322
* for some reason did not compile with pytorch 2.10 by @vince62s in https://github.com/eole-nlp/eole/pull/323
* Fixtrain by @vince62s in https://github.com/eole-nlp/eole/pull/324
* Dynamicshapes by @vince62s in https://github.com/eole-nlp/eole/pull/325

## 0.5.0

* fix space tok by @vince62s in https://github.com/eole-nlp/eole/pull/301
* fix gemma3 text model by @vince62s in https://github.com/eole-nlp/eole/pull/302
* add cuda ops by @vince62s in https://github.com/eole-nlp/eole/pull/303
* add backward pass to eole_ops rmsnorm + benchmark script by @vince62s in https://github.com/eole-nlp/eole/pull/305
* replace vLLM fused_moe by adhoc triton fused_moe with similar signature by @vince62s in https://github.com/eole-nlp/eole/pull/306
* add rope benchmark for custom ops vs pytorch implementation by @vince62s in https://github.com/eole-nlp/eole/pull/307
* refactor Optimizer class by @vince62s in https://github.com/eole-nlp/eole/pull/308
* compare inference speed Eole vs HF vs CT2 vs vLLM by @vince62s in https://github.com/eole-nlp/eole/pull/309
* add script to show diff between SDPBackend.EFFICIENT_ATTENTION and Fl… by @vince62s in https://github.com/eole-nlp/eole/pull/310
* add pytorch fused act by @vince62s in https://github.com/eole-nlp/eole/pull/311
* bug fixes and optimizations by @vince62s in https://github.com/eole-nlp/eole/pull/313
* torch.compile compliant transformer decoder + MHA - speed goes vrrrrrrmmmm by @vince62s in https://github.com/eole-nlp/eole/pull/316
* Cudagraphs implementation along torch compile by @vince62s in https://github.com/eole-nlp/eole/pull/318
* update benchmarks with cudagraphs by @vince62s in https://github.com/eole-nlp/eole/pull/319

## 0.4.4

* refactor use of vLLM ops - optimize tensor shapes for Rope by @vince62s in https://github.com/eole-nlp/eole/pull/289
* Refactor model class by @vince62s in https://github.com/eole-nlp/eole/pull/290
* Refactor dynamic iterator and tokenization workflow by @vince62s in https://github.com/eole-nlp/eole/pull/291
* Refactor train / train_single / trainer workflow for better readability - small fixes to distributed ops by @vince62s in https://github.com/eole-nlp/eole/pull/292
* Cleanrecipe by @vince62s in https://github.com/eole-nlp/eole/pull/293
* refactor inference_engine class and adjust distributed classes by @vince62s in https://github.com/eole-nlp/eole/pull/294
* Refactor encoders (more pythonic)   by @vince62s in https://github.com/eole-nlp/eole/pull/296
* refactor and clean adapters classes by @vince62s in https://github.com/eole-nlp/eole/pull/298
* Refactor decoder classes - cross attention / other implications by @vince62s in https://github.com/eole-nlp/eole/pull/299

## 0.4.3

* Dynamic batching server / OpenAI like API (on top of the proprietary one) / load test tool by @vince62s in https://github.com/eole-nlp/eole/pull/283
* Add eole-translator.py in a new `eole/apps` directory. Will add more apps example.
* few fixes by @vince62s in https://github.com/eole-nlp/eole/pull/284
* fix vllm regression in dispatch forward by @vince62s in https://github.com/eole-nlp/eole/pull/286

## 0.4.2

* Add Deepseek OCR demo scripts by @vince62s in https://github.com/eole-nlp/eole/pull/277
* various fixes + Ministral3 (3B/8B/14B) support by @vince62s in https://github.com/eole-nlp/eole/pull/279
* Support batches of images with HunyuanOCR by @vince62s in https://github.com/eole-nlp/eole/pull/280
* Add xdrope for HunyuanOCR (even though does not seem to improve results) by @vince62s in https://github.com/eole-nlp/eole/pull/281

## 0.4.1

* FusedMoE (vllm) + PDF to markdown with DeepSpeed-OCR by @vince62s in https://github.com/eole-nlp/eole/pull/270
* support HunyuanOCR model + fixes by @vince62s in https://github.com/eole-nlp/eole/pull/273
* fix #272 by @vince62s in https://github.com/eole-nlp/eole/pull/274
* Demo HunyuanOCR by @vince62s in https://github.com/eole-nlp/eole/pull/275

## 0.4.0

* feat: Add attention entropy monitoring during training by @chillum-codeX in https://github.com/eole-nlp/eole/pull/250
* replace awq_ext rmsnorm by vllm rmsnorm by @vince62s in https://github.com/eole-nlp/eole/pull/260
* Better timing log and performance boost with fused layers by @vince62s in https://github.com/eole-nlp/eole/pull/261
* Allow estimation only (no step decoding) by @vince62s in https://github.com/eole-nlp/eole/pull/263
* hunyuan estimator by @vince62s in https://github.com/eole-nlp/eole/pull/264
* partial fix to lora_embedding training by @vince62s in https://github.com/eole-nlp/eole/pull/265
* Deepseekocr by @vince62s in https://github.com/eole-nlp/eole/pull/266
* Takeover PR #238 by @vince62s in https://github.com/eole-nlp/eole/pull/267
* update README by @vince62s in https://github.com/eole-nlp/eole/pull/268

## New Contributors
* @chillum-codeX made their first contribution in https://github.com/eole-nlp/eole/pull/250

## 0.3.0

* minor fix by @vince62s in https://github.com/eole-nlp/eole/pull/232
* Gemma3 by @vince62s in https://github.com/eole-nlp/eole/pull/234
* prefixLM + possibility to split prompt/answer in src/tgt by @vince62s in https://github.com/eole-nlp/eole/pull/236
* Support for Hunyuan-MT-7B SOTA Model in WMT25 by @vince62s in https://github.com/eole-nlp/eole/pull/257

## 0.2.0

* Fix docs build/deploy by @francoishernandez in https://github.com/eole-nlp/eole/pull/216
* Enable HF nllb conversion by @francoishernandez in https://github.com/eole-nlp/eole/pull/204
* Introduce pure BF16 training with Kaha summation - (torch-optimi package) by @vince62s in https://github.com/eole-nlp/eole/pull/213
* Ensure unicode support, strip carriage returns from vocab by @ArtanisTheOne in https://github.com/eole-nlp/eole/pull/215
* Recipe to train estimator for Eurollm by @vince62s in https://github.com/eole-nlp/eole/pull/219
* Support Mistral-3.1-24B by @vince62s in https://github.com/eole-nlp/eole/pull/220
* Fix typo in wmt17 readme configuration names by @francoishernandez in https://github.com/eole-nlp/eole/pull/224
* better lora merging + fixes by @vince62s in https://github.com/eole-nlp/eole/pull/226

## 0.1.2

* quick fixes by @vince62s in https://github.com/eole-nlp/eole/pull/207
* push rope back to encoder/decoder by @vince62s in https://github.com/eole-nlp/eole/pull/208
* Keep track of datasets stats - log at validation by @vince62s in https://github.com/eole-nlp/eole/pull/209
* bug in estim translator by @vince62s in https://github.com/eole-nlp/eole/pull/210

## 0.1.1

* fix rope when very long sequence precision is key by @vince62s in https://github.com/eole-nlp/eole/pull/200
* Better fix for long rope (training was not optimized) by @vince62s in https://github.com/eole-nlp/eole/pull/201
* add filtertooshort transform by @vince62s in https://github.com/eole-nlp/eole/pull/202
* Basic pixtral support, paving the way for vision models 🖼️ by @francoishernandez in https://github.com/eole-nlp/eole/pull/153
* Clean / rename / simplify by @vince62s in https://github.com/eole-nlp/eole/pull/203

## 0.1.0

* reinstate cuda rmsnorm (much faster in fp16/awq) + ct2 enc/dec config by @vince62s in https://github.com/eole-nlp/eole/pull/167
* [patch] remove dummy_load, move gpu_ranks warning out of TrainingConfig by @francoishernandez in https://github.com/eole-nlp/eole/pull/168
* fix batch inference by @vince62s in https://github.com/eole-nlp/eole/pull/169
* Code clean-ups by @vince62s in https://github.com/eole-nlp/eole/pull/171
* 120 columns makes more sense on modern screens by @vince62s in https://github.com/eole-nlp/eole/pull/176
* refactor transformer decoder and revamp the left padding attention mask by @vince62s in https://github.com/eole-nlp/eole/pull/178
* Major refactoring of convert HF by @francoishernandez in https://github.com/eole-nlp/eole/pull/156
* [patch] handle self_attn_backend edge case by @francoishernandez in https://github.com/eole-nlp/eole/pull/180
* hotfix post #178 by @vince62s in https://github.com/eole-nlp/eole/pull/181
* fix update vocab param loading by @vince62s in https://github.com/eole-nlp/eole/pull/184
* remove verbosity at validation/scoring by @vince62s in https://github.com/eole-nlp/eole/pull/185
* [patch] Add missing `is_train` kwarg in `tokenize_id` by @francoishernandez in https://github.com/eole-nlp/eole/pull/187
* Hugging face dataset streaming support by @vince62s in https://github.com/eole-nlp/eole/pull/177
* misc fixes by @vince62s in https://github.com/eole-nlp/eole/pull/192
* Gemma2 support by @francoishernandez in https://github.com/eole-nlp/eole/pull/160
* [convert_HF] handle special tokens defined in tokenizer_config.json by @francoishernandez in https://github.com/eole-nlp/eole/pull/196
* patch max_length handling in tokenize_id by @francoishernandez in https://github.com/eole-nlp/eole/pull/197

## 0.0.3

* [patch] minor fixes for 0.0.2 by @francoishernandez in https://github.com/eole-nlp/eole/pull/109
* **Rework handling of special tokens** by @francoishernandez in https://github.com/eole-nlp/eole/pull/45
* [patch] get_transforms_cls after update_config_with_checkpoint by @francoishernandez in https://github.com/eole-nlp/eole/pull/110
* [patch] get_transforms_cls after update_config_with_checkpoint BIS by @francoishernandez in https://github.com/eole-nlp/eole/pull/111
* Updated translator.py to handle updated special token logic when computing alignments by @dameikle in https://github.com/eole-nlp/eole/pull/113
* clearer log by @vince62s in https://github.com/eole-nlp/eole/pull/112
* fix training tensor parallel by @vince62s in https://github.com/eole-nlp/eole/pull/115
* restore all_reduce directly but with detach.clone first - fix #115 by @vince62s in https://github.com/eole-nlp/eole/pull/116
* **Initial support for Metal Performance Shaders (MPS)** by @dameikle in https://github.com/eole-nlp/eole/pull/98
* Manage `share_decoder_embeddings` in `convert_HF`, misc fixes and improvements by @francoishernandez in https://github.com/eole-nlp/eole/pull/121
* Deduce share_decoder_embeddings from HF tie_word_embeddings flag by @francoishernandez in https://github.com/eole-nlp/eole/pull/123
* [docs] Upgrading docusaurus packages, should fix dependabot warnings by @francoishernandez in https://github.com/eole-nlp/eole/pull/124
* **add estimator in decoder-only** + clean code by @vince62s in https://github.com/eole-nlp/eole/pull/120
* fineweb10B/gpt2 recipe, and supporting changes by @francoishernandez in https://github.com/eole-nlp/eole/pull/32
* enable pure bf16 training by @vince62s in https://github.com/eole-nlp/eole/pull/133
* Update WMT17 recipe with working tokenization transforms examples by @francoishernandez in https://github.com/eole-nlp/eole/pull/129
* fixes #131, module 'eole.utils' has no attribute 'distributed' error when training multi-gpu by @isanvicente in https://github.com/eole-nlp/eole/pull/132
* add estimator in greedy inference by @vince62s in https://github.com/eole-nlp/eole/pull/135
* Some QOL config/saving improvements by @francoishernandez in https://github.com/eole-nlp/eole/pull/134
* fix #136. Updated eole/bin/model/average_models.py to work with safetensors model format. by @isanvicente in https://github.com/eole-nlp/eole/pull/137
* fix head dim in rope by @vince62s in https://github.com/eole-nlp/eole/pull/140
* fix autocast at scoring when doing AMP by @vince62s in https://github.com/eole-nlp/eole/pull/141
* Some minor fixes by @francoishernandez in https://github.com/eole-nlp/eole/pull/143
* fix lora lm head by @vince62s in https://github.com/eole-nlp/eole/pull/142
* fix missing pad change by @vince62s in https://github.com/eole-nlp/eole/pull/148
* flash_attn_func does not support padding mask maybe we need to drop a… by @vince62s in https://github.com/eole-nlp/eole/pull/149
* fix maybe_retranslate when number of newline does not match by @vince62s in https://github.com/eole-nlp/eole/pull/150
* **Supporting HF tokenizers** by @francoishernandez in https://github.com/eole-nlp/eole/pull/122
* **Model Validator Recipe** by @francoishernandez in https://github.com/eole-nlp/eole/pull/146
* apply bytefallback at detok (onmt_tokenize with sentencepiece) by @vince62s in https://github.com/eole-nlp/eole/pull/155
* patch eos_token_id list handling by @francoishernandez in https://github.com/eole-nlp/eole/pull/158
* **Compile and Ctranslate2 support** by @vince62s in https://github.com/eole-nlp/eole/pull/161
* Move predict config update from model loading to config validation by @francoishernandez in https://github.com/eole-nlp/eole/pull/163
* EuroLLM web translator for 35 languages by @vince62s in https://github.com/eole-nlp/eole/pull/164

## 0.0.2

* Refactor position encoding configuration by @vince62s in https://github.com/eole-nlp/eole/pull/60
* fix update vocab by @vince62s in https://github.com/eole-nlp/eole/pull/63
* bfloat16 support, and an attempt at homogenizing model_dtype & precision by @francoishernandez in https://github.com/eole-nlp/eole/pull/54
* Fix prefix and suffix transforms - avoid adding empty suffix or prefix by @sersh88 in https://github.com/eole-nlp/eole/pull/57
* fix the incorrect dockerimages in the ReadMe by @aaaallleen in https://github.com/eole-nlp/eole/pull/68
* Remove unnecessary optim in convert_HF by @francoishernandez in https://github.com/eole-nlp/eole/pull/71
* Add onmt_config converter to facilitate switch by @francoishernandez in https://github.com/eole-nlp/eole/pull/69
* Update some FAQ sections by @francoishernandez in https://github.com/eole-nlp/eole/pull/74
* Added TER and BLEU for early stopping  by @aaaallleen in https://github.com/eole-nlp/eole/pull/73
* [fix] fix normalize and clean transforms config management by @francoishernandez in https://github.com/eole-nlp/eole/pull/87
* [docs] Fix quickstart config and command by @francoishernandez in https://github.com/eole-nlp/eole/pull/90
* add head_dim setting when diff from hidden // heads by @vince62s in https://github.com/eole-nlp/eole/pull/78
* Some MHA and RoPE refactoring, llama-3.1 rope_scaling by @francoishernandez in https://github.com/eole-nlp/eole/pull/91
* Fixed variable referenced before assignment when position_embeddings is None error by @dameikle in https://github.com/eole-nlp/eole/pull/95
* Send src_pad_mask and tgt_pad_mask to decoder in _align_forward by @dameikle in https://github.com/eole-nlp/eole/pull/96
* Fixdistrib by @vince62s in https://github.com/eole-nlp/eole/pull/100
* fix added tokens by @vince62s in https://github.com/eole-nlp/eole/pull/101
* Support mapped tokens eg: <im_start> ==> ｟im_start｠in inference.yaml … by @vince62s in https://github.com/eole-nlp/eole/pull/102
* add wmt22 recipes with TowerInstruct and Llama3.1 LLMs by @vince62s in https://github.com/eole-nlp/eole/pull/103
* Remove duplicate sentencepiece requirement by @francoishernandez in https://github.com/eole-nlp/eole/pull/104
* [patch] Adapt some warning behaviours for reduced verbosity by @francoishernandez in https://github.com/eole-nlp/eole/pull/105
* [patch] Update precision to compute_dtype in forgotten places by @francoishernandez in https://github.com/eole-nlp/eole/pull/106
* Inference server, lots of related changes by @francoishernandez in https://github.com/eole-nlp/eole/pull/42

**Full Changelog**: https://github.com/eole-nlp/eole/compare/0.0.1...0.0.2


## 0.0.1
* mlp refact by @vince62s in https://github.com/eole-nlp/eole/pull/1
* fix llama3 and parallel_residual by @vince62s in https://github.com/eole-nlp/eole/pull/4
* fixed mismatch between mask and batch dimensions by @l-k-11235 in https://github.com/eole-nlp/eole/pull/6
* simplify LayerNorm access as a constant by @vince62s in https://github.com/eole-nlp/eole/pull/7
* Fix the checkpoint directory cleaning by @l-k-11235 in https://github.com/eole-nlp/eole/pull/10
* Modify default model config behaviour by @francoishernandez in https://github.com/eole-nlp/eole/pull/8
* rename num_kv remove multiquery by @vince62s in https://github.com/eole-nlp/eole/pull/12
* fix mmlu config by @vince62s in https://github.com/eole-nlp/eole/pull/13
* Fix the tokenizer saving in the HF converter by @l-k-11235 in https://github.com/eole-nlp/eole/pull/14
* remove unsused average attn by @vince62s in https://github.com/eole-nlp/eole/pull/15
* MHA refac: rope without complex operations + query only as input of the forward by @vince62s in https://github.com/eole-nlp/eole/pull/20
* Revert "MHA refac: rope without complex operations + query only as input of the forward" by @vince62s in https://github.com/eole-nlp/eole/pull/22
* missing removal of average attn by @vince62s in https://github.com/eole-nlp/eole/pull/23
* `config.models.BaseModelConfig._override_values` updates everything once by @francoishernandez in https://github.com/eole-nlp/eole/pull/24
* [fix] Patch lora bin to dump json config by @francoishernandez in https://github.com/eole-nlp/eole/pull/28
* review flash/sdpa arg by @vince62s in https://github.com/eole-nlp/eole/pull/25
* fix missing layers names by @vince62s in https://github.com/eole-nlp/eole/pull/30
* Split MHA by @vince62s in https://github.com/eole-nlp/eole/pull/29
* Resize the key_pad_mask by @l-k-11235 in https://github.com/eole-nlp/eole/pull/36
* [patch] upgrade docusaurus deps, fix build script by @francoishernandez in https://github.com/eole-nlp/eole/pull/37
* Add gpt2 converter, hellaswag eval tool, misc fixes by @francoishernandez in https://github.com/eole-nlp/eole/pull/38
* Forgot hellaswag.py tool in #38 by @francoishernandez in https://github.com/eole-nlp/eole/pull/39
* estim lambda scheduler by @vince62s in https://github.com/eole-nlp/eole/pull/40
* Add support for XLM-Roberta-XL (and XXL) conversion by @vince62s in https://github.com/eole-nlp/eole/pull/41
* Some fixes, get rid of data_task, homogenize model_task to model_type by @francoishernandez in https://github.com/eole-nlp/eole/pull/43
* Some improvements to config.json readability by @francoishernandez in https://github.com/eole-nlp/eole/pull/44
* [docs] Github Actions workflow to facilitate docs deployment by @francoishernandez in https://github.com/eole-nlp/eole/pull/47
* [fix] Allow to build_vocab with full train config, patch vocab validation by @francoishernandez in https://github.com/eole-nlp/eole/pull/49
* Enable PyPI release workflow by @francoishernandez in https://github.com/eole-nlp/eole/pull/50
* [fix] Fix paths in wiki_103 recipe, add pyarrow opt requirement by @francoishernandez in https://github.com/eole-nlp/eole/pull/51
* Estim first token instead of average by @vince62s in https://github.com/eole-nlp/eole/pull/46
* Add Recipe to train a cometkiwi-like encoder model (which can be used to score sentence pairs) by @vince62s in https://github.com/eole-nlp/eole/pull/53
* Simplify __init__ files, remove some unused code by @francoishernandez in https://github.com/eole-nlp/eole/pull/52

**Full Changelog**: https://github.com/eole-nlp/eole/commits/0.0.1rc1
