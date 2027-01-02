# Architecture map

Read this before the code. It answers three questions:

- What are the layers, and which direction may an import flow?
- Which package owns the behaviour I am looking for?
- How do I add a model, a backend or an endpoint without touching dispatch code?

This page describes the intended structure and, where reality differs, says so
under [Known deviations](#known-deviations-from-the-layering). Nothing here is
generated: edit it when the layout changes, the same way you would edit
`eole/modules/README.md`.

## The layers

The Python API, CLI and HTTP server are entry points into shared training
and inference code. An entry point translates a caller's intent into a task.
The runtime decides how to execute that task on the available devices.

| # | Layer | Packages | Owns |
|---|---|---|---|
| 1 | Schema | `eole/config/`, `eole/constants.py` | Pydantic config classes and enums. The single source of defaults. |
| 2 | Blocks | `eole/modules/`, `eole/decoders/`, `eole/encoders/`, `eole/adapters/` | `nn.Module`s: attention, MLP, MoE, quantization wrappers, encoder/decoder stacks, vision→text projectors. |
| 3 | Model | `eole/models/` | Assembles blocks into a model, loads checkpoints, exposes `for_training` / `for_inference`. |
| 4 | Data and metrics | `eole/data/`, `eole/transforms/`, `eole/scorers/` | Corpora → transform pipe → numericalized batches; metric adapters. |
| 5 | Execution | `eole/predict/`, `eole/training/` | Inference engines, decoding, per-process training, optimization and objectives. |
| 6 | Interfaces | `eole/api/`, `eole/bin/`, `eole/server/` | Python workflows, command-line arguments and HTTP requests. |
| — | Kernels | `eole/ops/`, `eole/triton/`, `csrc/` | CUDA/Triton entry points called from layer 2. |
| — | Cross-cutting | `eole/utils/` | Logging, device management and distributed operations. |

Layers 1 → 6 are a stack: an import points downward. Kernels are called by layer
2 and depend on nothing above it. Shared utilities have callers at every layer.
Keep their dependencies narrow so importing a helper cannot start a cycle.

## Import direction

```
   Interface (layer 6)                Execution (layer 5)
   Inference: api/, bin/, server/  →  predict/engine.py → task predictors
   Training:  api/, bin/run/train.py → training/launcher.py → training/worker.py → training/trainer.py

   Both paths use data/, transforms/ and scorers/    layer 4 - data
                        eole/models/                    layer 3 - assembly
                          /        \
                         v          v
              eole/decoders/      eole/encoders/        layer 2 - blocks
              eole/adapters/ <--- eole/modules/
                         \          /
                          v        v
                     eole/ops/   eole/triton/           kernels

   eole/config/, eole/constants.py                       layer 1 - imported by all
   eole/utils/                                           cross-cutting
```

Rules worth preserving, because each one has a concrete cost when broken:

| Rule | Why | Status |
|---|---|---|
| `config/` imports nothing from `predict`, `server` or `bin` | Config must be usable by tests, docs and tools without pulling in torch model code | Checked by `tests/test_runtime_boundaries.py` |
| `predict/` never imports `server/` | Decoding must be reusable outside HTTP | Checked by `tests/test_runtime_boundaries.py` |
| `data/`, `transforms/`, `decoders/` and `modules/` stay independent of execution and interfaces | Data processing and model construction can run without prediction or training | Checked by `tests/test_runtime_boundaries.py` |
| Execution modules keep imports of `api/`, `server/` and `bin/` out of shared runtime code | Python, CLI and HTTP callers can share the same implementation | Checked by `tests/test_runtime_boundaries.py` |
| `models/` never imports `bin/` | A library must not depend on its CLI | Checked by `tests/test_runtime_boundaries.py` |
| `scorers/` stays independent of training and interfaces | Metrics serve prediction and training callers | Checked by `tests/test_runtime_boundaries.py` |
| Within Eole, `utils/` depends on `utils`, `config` and `constants` | Everything imports `utils/`; upward imports there create cycles | Import higher layers directly from their owning packages |

[`test_runtime_boundaries.py`](../tests/test_runtime_boundaries.py) checks imports
inside functions and type guards as well as at module scope. Import each
implementation from its owning package. The changelog lists the replacement import paths.

## Where does a new feature go?

| Responsibility | Owner |
| --- | --- |
| Public Python parameters, result types, workflow composition and context managers | `eole/api/` |
| Training launch, process supervision, objectives and optimization | `eole/training/` |
| Inference execution, batching, streaming, worker startup, result collection and shutdown | `eole/predict/engine.py`, `parallel.py` and `continuous_service.py` |
| Search, token limits, prompt construction and placeholder checks | `eole/predict/` |
| Parsing and reconstructing documents independently of the model | `eole/data/documents.py` |
| HTTP admission, deadlines, request queues, SSE and workspace state | `eole/server/` |
| Flags, configuration files and shell output | `eole/bin/` |

For example, `TranslationPipeline` requests one translation per segment,
checks for incomplete results, optionally scores clean source and target
pairs, and reconstructs the document. The engine executes the batch and
reports whether the output limit was reached. A pipeline can request weight
release when it closes. The engine owns worker shutdown and memory cleanup.
The workspace reuses prompt and document helpers directly so it can retain
its own streaming and cancellation lifecycle.

### Distributed execution

Keep topology and synchronization below the public workflow. A caller may
request a supported execution mode. The runtime validates it before loading
weights and owns rank assignment, process groups, worker errors and shutdown.
`eole.training.train(config)` accepts a validated `TrainConfig`. The CLI
and Python callers share this launcher. On each host, the position in
`training.gpu_ranks` selects a local device and the value identifies the
global rank. Data-parallel workers partition the corpus by global rank
and world size. Tensor-parallel workers share inputs and load their own
weight slices. The current launch supplies the topology even on resume.

The trainer averages gradients across data replicas and uses the mean
per-rank token or sentence count to normalize the global batch once.
Rank zero decides early stopping and broadcasts that decision before
the final checkpoint. Workers skip the cleanup barrier on exceptions.
PyTorch propagates failures and stops local peers. COMET feature
extraction and export require one process.

`InferenceEnginePY` delegates native multi-GPU requests to
`eole/predict/parallel.py`, which owns the coordinator, inference workers
and tensor-parallel bias preparation. Both runtimes share
process-group setup and cleanup in `eole/utils/distributed.py`.
The same module provides the rank-zero broadcast used by
decoding and model code.

Each inference worker receives its operation, input and settings together.
The engine waits for every worker to load. A worker exception or
disconnect aborts the group and raises an error identifying the rank.
Create a new engine after a worker failure. Call `terminate()` in a
`finally` block.

- Data-parallel workers use the same corpus partition for list and file
  prediction and scoring. With two workers, one reads rows 1, 2, 5, 6 and
  the other reads 3, 4, 7, 8. The coordinator restores input order and keeps
  each row's hypotheses, scores and estimates together. File-based quality
  estimators that bypass the iterator cannot use this partition.
- Tensor-parallel workers process the same input. Only rank zero contributes
  the replicated output bias of row-parallel projections. The engine returns
  rank zero's results once.
- For decoder-only generation with right padding, the iterator groups
  prompts of equal token length. This keeps the entire prompt in prefill
  when partitioning changes its batch neighbours. Batches can be smaller
  with varied prompt lengths. Left-padded generation and LM scoring keep
  mixed-length batches.
- `output_limit_reached` reports whether any worker reached the output limit
  during the last text prediction. It is a request-level flag. Scoring
  leaves it unchanged.

`TranslationPipeline` uses the native engine for single-host data and tensor
parallelism. Public pipelines validate consecutive visible devices in
`eole/api/execution.py`. The translation pipeline prepares prompts before
dispatch. It checks completion and validates the ordered translations before
scoring them once in the parent and reconstructing the document. Native
streaming, CT2 and generation-time reranking still require one process.

## Package by package

`eole/config/`
: Pydantic v2 models, all inheriting `Config` (`config/config.py`), which pins
  `extra="forbid"` and `validate_assignment=True`. One class per bin —
  `TrainConfig`, `PredictConfig`, `BuildVocabConfig` in `config/run.py` — composed
  by multiple inheritance from smaller mixins (`RunningConfig`, `DecodingConfig`,
  `LoRAConfig`, `QuantizeConfig`, `LoggingConfig`). Model architectures are
  subclasses in `config/models.py`, collected into a discriminated union
  `ModelConfig` keyed on the `architecture` field; `build_model_config` is that
  union's validator. `config/cli.py` turns a config class into argparse flags.
  Precedence, weakest to strongest: pydantic defaults, then the checkpoint's
  `config.json` (which only fills fields you did not set), then YAML, then a flag
  passed explicitly on the command line. See `docs/source/Config/config.md` for
  general override rules.

  Configure voice activity detection (VAD) in the prediction YAML, CLI or Python
  API. The transcription checkpoint cannot select a VAD model or enable VAD
  automatically. The `-vad` CLI argument accepts a JSON object containing the
  detector's local path or Hugging Face ID, optional `revision` and speech detection
  settings. Explicit settings override defaults in the VAD model's `config.json`.
  To enable VAD, set `vad_mode` to `chunk_skip` or `segment`.

`eole/models/`
: The assembly layer. `models/model.py` holds `BaseModel` plus one class per
  topology (`EncoderDecoderModel`, `DecoderModel`, `EncoderModel`,
  `EncoderDecoderScoringModel`, `EncoderScoringModel`, and the vision/audio
  variants) and the `build_*` factories. `models/registry.py::get_model_class`
  maps a config to a topology. Whisper and Cohere Transcribe share
  `AudioEncoderDecoderModel`, which projects encoder states to the decoder
  width when needed and attaches optional CTC and boundary heads from
  `modules/alignment/heads.py`. `models/checkpoint_io.py` owns the native checkpoint
  loader. Strict loads report missing required tensors and unexpected keys
  together. Full training checkpoints include frozen weights so a fresh model
  can resume. Older checkpoints that omitted frozen weights need those tensors
  restored from the original base model before strict loading. LoRA adapter
  saves remain separate.
  `models/hf_loader.py`
  remaps Hugging Face tensors in memory. It shares the architecture, tensor,
  and tokenizer tables in `models/hf_mappings.py` with the HF converter.
  `models/hf_config.py` translates HF model settings and quantization metadata
  for both paths. `models/hf_tokenizer_assets.py` imports HF tokenizer metadata
  and builds tokenizer assets for direct loading and HF and COMET conversion.
  `models/hf_checkpoint.py` resolves and reads HF checkpoints with packed
  tensor adapters from `models/hf_compressed_checkpoint.py`. The HF converter
  uses these readers and writes the Eole output shards.
  `models/model_saver.py` writes checkpoints, and `models/hf_resolver.py`
  decides whether a repo ID is a pre-converted Eole repository.

`eole/decoders/` and `eole/encoders/`
: The layer stacks. `decoders/transformer.py` is the main one: it owns the
  forward dispatch, the CUDA-graph replay and the looped-decoder schedule. The
  rest of the decoder is one concern per file: `transformer_layer.py` is the
  layer that gets stacked (the MTP head reuses it too), `attn_masks.py` builds
  the causal, image-aware and chunked-prefill masks, `kv_cache.py` allocates,
  grows and releases the per-layer caches, and `chunked_prefill.py` runs a long
  prefill in windows with the optional prefill cache. Those three are mixins, so
  their methods still read `self` exactly as they did inline.
  `encoders/vision.py` and `encoders/deepseek_sam.py` implement vision encoders.
  `encoders/audio.py` (Whisper), `encoders/conformer.py` (FastConformer) and
  `encoders/wav2vec2.py` implement `AudioEncoderBase`, which reports valid lengths
  after subsampling.
  `str2enc` and `str2dec` in the package `__init__.py` are the type → class
  tables used by the model builders.

`eole/adapters/`
: Vision→text projectors feeding a text decoder, registered in `str2adapter`.

`eole/modules/`
: The building blocks, split by concern. **Start with
  [`eole/modules/README.md`](../eole/modules/README.md)** — it documents the layout,
  the layering rules, and the `modules/` vs `utils/` boundary better than this page
  can. Three registries live here: `QUANT_BACKENDS` (`modules/quant/__init__.py`),
  `EXPERT_EXECUTORS` (`modules/moe/expert_execution.py`), and the kernel dispatch
  in `modules/gdn/kernels.py`.

`eole/ops/` and `eole/triton/` and `csrc/`
: Kernel surfaces. `csrc/` builds the `eole._ops` extension (RMSNorm, rotary,
  fused activations, Marlin GEMMs); `eole/ops/__init__.py` is the Python facade
  that resolves each op to the extension, a torch fallback, or a `custom_op`
  registration needed by `torch.compile`; `eole/triton/` holds the Triton kernels.
  Layer 2 code imports from `eole.ops`, never from `csrc/` directly.

`eole/data/`
: Everything between a file on disk and a batch tensor: corpus readers
  (`text_corpus.py`, `audio/corpus.py`, `image_utils.py`), tokenization helpers
  (`text_utils.py`), vocabulary construction (`vocab.py`), vocabulary I/O
  (`vocab_io.py`), and the dynamic batch iterator (`batching.py`).
  `alignment.py` handles token alignments and `documents.py` preserves document structure.
  `chat_template.py` and the SFT transform share validation in `messages.py`.
  `audio/chunking.py` splits waveforms into absolute sample spans;
  `audio/vad.py` turns frame probabilities from a `VADBase` detector (`modules/vad/`)
  into speech spans using the same `AudioChunk` type.
  `audio/utils.py` extracts mel features and pads them into batches.

`eole/transforms/`
: Corpus-level text pre/post-processing. Each transform registers itself with
  `@register_transform("name")` into `AVAILABLE_TRANSFORMS`; the configured list
  runs through `TransformPipe`. Order matters and is currently enforced by
  per-transform assertions.

`eole/scorers/`
: Thin metric adapters (sacreBLEU, chrF, TER, COMET, MetricX) registered with
  `@register_scorer` into `AVAILABLE_SCORERS`, so a metric can be used both for
  validation and for scoring models. `model_scorer.py` handles input templates, segment
  rows and batch retries. Built-ins load on first registry access so importing
  `metricx_inputs.py` stays lightweight. `comet_inputs.py` prepares COMET inputs for both
  prediction and training.

`eole/utils/`
: `logging.py` configures logging, `device.py` selects devices and autocast settings,
  and `distributed.py` handles process groups and collectives. `misc.py` contains
  tensor helpers, random seeding, path checks and optional dependency errors.

`eole/decoders/decoder_graph.py`
: Capture and replay decoder calls. The decoder accepts a verifier configured by prediction.

`eole/predict/speculation/`
: Speculative sampling, continuous MTP and DFlash2, graph adapters and the
  compiled verifier cache. Draft weights live in `modules/speculation/`.
  The scheduler keeps per-request decoder state in `predict/request_cache.py`.

`eole/predict/`
: `engine.py` defines the common file, list and scoring operations and the
  native PyTorch engine. `ct2_engine.py` implements the optional CTranslate2
  backend. `parallel.py` manages inference processes. For continuous batching,
  `continuous_service.py` owns the worker, schedules requests and delivers
  tokens independently of HTTP.

  `generate_utils.py` generates and scores in-memory batches with an existing
  model. `backends.py` prepares inference projections and reports the selected
  implementations. Device-specific kernel dispatch stays in `modules/`.

  `decode_strategy.py` + `greedy_search.py` + `beam_search.py` implement
  search; `prediction.py` holds the batched result type; `generator.py`,
  `translator.py`, `encoder_predictor.py` and the two scorer predictors are per-task
  drivers. Two audio drivers reuse `Translator` search: `audio/predictor.py` handles
  Whisper's timestamp seeking; `audio/transcription.py` decodes Cohere's prompted
  chunks and rejoins them per recording. Both can use a speech detector,
  loaded once per predictor on first use. `chunk_skip` skips silent windows
  on Whisper's seek grid or filters Cohere's energy-based chunks. `segment`
  groups speech spans with `data/audio/chunking.py` up to each model's chunk limit,
  preserving internal gaps and absolute sample offsets.
  `audio/settings.py` resolves each request from the configured defaults and
  passes only supported search options to the generic predictor. `audio/timestamps.py`
  validates timestamp requests and serializes captions in absolute recording
  seconds. Segment selection and word alignment are separate: Whisper uses
  timestamp tokens or speech spans for segments. `alignment/whisper.py` uses
  cross-attention DTW for words, excluding encoder padding before smoothing
  VAD windows. It retains trailing punctuation in word text without assigning
  the punctuation's duration to speech. In `segment` mode, `alignment/vad.py`
  trims word edges in pauses using the original, unmerged speech spans.
  `alignment/cohere.py` maps generated or supplied text to labels and
  uses `alignment/ctc.py` to find CTC paths and optionally
  refine word boundaries. `audio/wav2vec2.py` uses greedy CTC decoding.
  `InferenceEnginePY.align_audio()` times a supplied transcript using the
  configured aligner or the model's native aligner, without transcription or VAD.
  Aligners convert frames to absolute time; the formatter never shifts timestamps.
  `continuous*.py` are the continuous-batching
  runners; `streamer.py` pushes tokens out while decoding.

`eole/api/`
: Import `TranslationPipeline`, `TranslationResult`, `TranslatedDocument`
  and `translate_subtitles` from `eole.api`. See the [translation recipe](../recipes/translation/python.md).
  `TrainingPipeline` validates independent recipe copies and delegates to
  `eole.training.train`. The training runtime delivers progress from the lowest local rank
  to the parent process. The top-level `eole` package lazily exposes the public
  pipelines, their results and `TrainingProgress`. See the
  [training recipe](../recipes/wmt17/python.md) and [transcription, generation and scoring examples](../recipes/python-pipelines.md).

`eole/server/`
: FastAPI application. `app.py::create_app` builds the app and calls the
  `register_*` functions, one per protocol or workspace page
  (`openai_chat.py`, `anthropic.py`, `responses.py`, `ui*.py`). `model.py` owns
  model lifecycle and the request queue, and exposes `require_model()`, the one
  404 every route raises for an unknown model. `output_parser.py` holds the incremental scanner
  shared by the chat and Responses streamers (one loop, two policies);
  `streaming.py`, `lifecycle.py`, `tool_parsing.py`, `utils.py` are the shared
  helpers.

`eole/bin/`
: The CLI. Each command family declares its commands in its own manifest,
  `eole/bin/<group>/__init__.py`: the name typed on the command line, the module
  and class that implement it, and its one-line help. `eole/bin/__init__.py`
  concatenates the manifests into `COMMANDS`, `main.py` builds the argparse tree
  from it, and `tests/test_bin_registry.py` keeps the manifests in sync with
  the modules on disk. Name and help live in the manifest rather than on the
  class because importing a command module costs seconds, and `main.py` imports
  only the selected one — that is what keeps `eole --help` free of torch. `run/`
  holds the four user-facing verbs (`train`, `predict`, `build_vocab`, `serve`);
  `convert/` holds the HF/GGUF/COMET/MetricX/Silero checkpoint converters; `model/` holds
  checkpoint utilities; `tools/` holds standalone evaluation scripts. **Note:**
  despite the name, `bin/convert/` and `bin/tools/` also contain reusable library
  code — see the deviations.

`tests/`
: The test suite, run with `pytest` from the repository root. It sits beside
  `eole/` rather than inside it: `find_packages()` excludes it and `MANIFEST.in`
  prunes it, so neither the wheel nor the sdist ships test code or fixtures.
  It keeps an `__init__.py` on purpose — the GPU workflow selects tests as
  `python -m unittest tests.test_x`, and a namespace package would lose that
  selector to any installed `tests` package. Module paths are one level
  shallower than they look — `Path(__file__).parents[1]` is the repository root,
  `parents[0]` is `tests/`.

`eole/training/`
: `launcher.py` selects CPU, one GPU or distributed execution.
  `parallel.py` starts ranks and coordinates collective decisions.
  `worker.py` prepares each process, its model, optimizer and iterators.
  `reporting.py` and `statistics.py` track training progress.
  `rl_loss.py` and `attention_entropy.py` support training objectives.
  `trainer.py` owns the loop and gradient synchronization.
  `earlystopping.py` tracks patience and looks up metric direction in the scorer registry.
  `loss.py` computes supervised losses and batch statistics.
  `validation.py` builds validation predictors and collects predictions and
  references for training metrics.
  `optimizers.py` builds optimizers and manages learning-rate schedules and AMP scaling.
  `muon.py` supplies compensated Muon updates for pure FP16 and BF16 training.
  `trainer_rl.py` extends the loop for REINFORCE and `comet.py` fits a
  COMET scoring head.

Root modules
: `eole/__init__.py` reads the `EOLE_*` environment switches and sets the Triton
  cache directory. `constants.py` holds the enums and token defaults.

## Registries: how to extend without editing dispatch

Every extensible axis is a dict or a decorator, not an `if/elif`. Use the same
pattern for anything new.

| To extend | Register in | Symbol |
|---|---|---|
| Encoder type | `eole/encoders/__init__.py` | `str2enc` |
| Audio predictor | `eole/predict/__init__.py` | `AUDIO_PREDICTORS` (by architecture) |
| Audio chunking strategy | `eole/data/audio/chunking.py` | `AUDIO_CHUNKERS` + `AudioChunkingConfig.strategy` |
| Hugging Face architecture | `eole/models/hf_mappings.py` | `ARCH_TABLE` + `MODEL_OVERRIDES` (tensors and config callbacks) |
| Decoder type | `eole/decoders/__init__.py` | `str2dec` |
| Vision→text projector | `eole/adapters/__init__.py` | `str2adapter` |
| Model architecture | `eole/config/models.py` | `ModelConfig` union + `build_model_config` |
| CLI command | `eole/bin/<group>/__init__.py` | `COMMANDS` |
| Text transform | `eole/transforms/<file>.py` | `@register_transform("name")` |
| Metric | `eole/scorers/<file>.py` | `@register_scorer("name")` |
| Quantized weight format | `eole/modules/quant/__init__.py` | `QUANT_BACKENDS` / `register_quant_backend` |
| MoE expert execution backend | `eole/modules/moe/expert_execution.py` | `EXPERT_EXECUTORS` |
| Fused activation | `eole/constants.py` | `ACTIVATION_FUNCTIONS` |

`EXPERT_EXECUTORS` is the reference implementation of the pattern: a factory dict,
a lookup in `build_expert_executor`, and an error message that lists the valid
keys. Copy that shape.

An architecture needs a schema in `config/models.py` and mappings for each
supported checkpoint format. For Hugging Face, `config_from_hf` supplies the
model settings. Register `processor_from_hf` to require `processor_config.json`
and `generation_from_hf` to adapt decoding options. Both direct loading and
conversion use these callbacks. `HF_TOKENIZER_REQUIRED` lists architectures
whose predictors require the HF tokenizer even for non-text inputs. GGUF
mappings live in `bin/convert/convert_gguf.py`.

## Two traces

**Training, `eole train -config recipe.yaml`**

1. `eole/bin/main.py` dispatches to `bin/run/train.py::Train.run`.
2. `RunBin.build_config` merges YAML and CLI flags into a `TrainConfig`.
3. `eole.training.train` validates the job. Distributed jobs spawn a process
   for each local rank through `training/parallel.py`.
4. `training/worker.py::train_worker` initializes logging, seeds, checkpoint
   metadata, vocabularies, transforms, the model and batch iterators.
5. `training/trainer.py::Trainer.train` runs the forward pass, loss,
   optimizer update, validation and checkpointing.

**Serving, `POST /v1/chat/completions`**

1. `eole serve -c server_conf.yaml` → `bin/run/serve.py::Serve.run` →
   `server/app.py::create_app`, which loads the configured models and calls
   `register_openai_chat` (and the other protocol registrars).
2. The route resolves the model on `server/model.py::Server`, which owns the
   request queue.
3. The server calls `predict/engine.py::InferenceEnginePY`. With continuous
   batching enabled, the engine starts `predict/continuous_service.py` and
   the server submits requests to that worker.
4. The worker prepares prompts through `eole/data/` and schedules
   prefill and decode steps on the continuous runner.
5. Tokens stream back through `predict/streamer.py` into the protocol adapter,
   which re-serialises them in OpenAI (or Anthropic, or Responses) shape.

## Where do I add…

| Task | Start here |
|---|---|
| A new model architecture | `config/models.py` (new config + add to `ModelConfig`), `models/hf_mappings.py` for HF; `models/model.py` and `models/registry.py` only for a new topology |
| A new attention variant | `modules/attention/`, then the dispatch in `decoders/transformer.py` |
| A new quantization format | `modules/quant/` (`QUANT_BACKENDS`) plus a kernel in `csrc/quantization/` or `eole/triton/` |
| A new MoE execution backend | `modules/moe/expert_execution.py` (`EXPERT_EXECUTORS`) |
| A new search strategy | `predict/decode_strategy.py` subclass, then the branch that builds it in `build_decode_strategy()` |
| A new protocol endpoint | `server/<protocol>.py` with a `register_<protocol>(app, server)` function, wired in `server/app.py::create_app` |
| A new CLI command | a module under `eole/bin/<group>/` with `add_args` and `run`, plus an entry in that family's `COMMANDS` manifest |
| A new text transform | `transforms/<name>.py` with `@register_transform`, then document it in `docs/source/Config/transforms.rst` |
| A new metric | `scorers/<name>.py` with `@register_scorer` |

## Known deviations from the layering

These are real today. Listing them keeps the rest of this page trustworthy.

- `decoders/ensemble.py` contains `EnsembleModel`, which is a *model*, not a
  decoder, and is not reachable from `str2dec`.
- `modules/legacy/` is not uniformly legacy: `stacked_rnn.py` backs the default
  RNN path, `cnn_factory.py` provides blocks for the CNN encoder and decoder,
  and `sparse_activations.py` is used by live attention code.
- `ops/__init__.py` resolves one name across several implementations at import
  time, and `_CPP_OPS_AVAILABLE` means "extension imported **and** CUDA present".

## Further reading

- [`eole/modules/README.md`](../eole/modules/README.md) — block layout and
  layering rules for `modules/`.
- [`docs/source/Config/config.md`](source/Config/config.md) — config precedence.
- [`docs/source/Config/transforms.rst`](source/Config/transforms.rst) —
  auto-generated field reference for the transform *config* classes. The registry
  names you write in YAML (`bart`, `switchout`, `onmt_tokenize`, …) are declared
  with `@register_transform` in `eole/transforms/`.
- [`CONTRIBUTING.md`](../CONTRIBUTING.md) — docstring conventions and the
  pre-PR checklist.
- [`recipes/README.md`](../recipes/README.md) — task-oriented, end-to-end
  examples.
