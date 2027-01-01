# Inference comparisons

Use the paired runs below to find the first change in a greedy completion,
measure the effect of quantization on a small translation task, and track
throughput alongside quality. The [measured examples](RESULTS.md) show how
to interpret differences on a single GPU.

| Task | Reference | Candidate | Measurements |
|---|---|---|---|
| translation | Qwen3.5-0.8B BF16 | Runtime dense INT8 | Token decisions, selected scores, chrF, tokens/s |
| scoring | COMETKiwi FP32 compute | FP16 compute on the same converted weights | Segment score differences, segments/s |
| audio | Transformers Whisper tiny, batch 1 | Eole batch 1, then Eole batch 4 | Exact transcripts, normalized WER, real-time factor |
| mtp (optional) | Qwen3.8-27B INT4 greedy | Same weights with three native draft tokens | First divergent decision, margins, acceptance |

## Reproduce a run

Start at the repository root with this checkout installed, CUDA ops, FlashAttention,
FLA, SacreBLEU and the [audio benchmark dependencies](../audio/README.md#reproduce).
Use an idle GPU. The MTP profile needs the larger [Qwen checkpoint with MTP
heads](../../recipes/qwen38/README.md#hardware-and-checkpoint).

[models.json](models.json) records the source, available revision, exact converted
weight digest, ordered profiles and recipe for each measured checkpoint. COMETKiwi
only has a local weight digest. Keep local paths out of the registry. For example,
create a local `assets.json` with the following keys for the tasks you run.

```json
{
  "translation": {"model": "/models/qwen3.5-0.8B"},
  "scoring": {"model": "/models/cometkiwi22-eole-fp16"},
  "audio": {
    "model": "/models/whisper-tiny/eole",
    "snapshot": "/models/whisper-tiny/hf",
    "data": "/datasets/fleurs/data.json"
  },
  "mtp": {"model": "/models/Qwen3.8-27B-INT4"}
}
```

All model paths point to converted Eole directories. Download the Whisper
snapshot with `hf download openai/whisper-tiny --revision 169d4a4341b33bc18d8881c4b69c2e104e1cc0af --local-dir /models/whisper-tiny/hf`
and keep its Hub metadata. [Freeze at least four short clips](../audio/README.md#freeze-the-input)
with references. The example uses eight. To use a different conversion, inspect
the source, compute `sha256sum /models/example/model.00.safetensors` and pass
an updated private copy of the registry with `--registry`. The current registry
expects single-shard conversions. A change to checkpoint files starts a new
comparison series.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
python -m benchmarks.parity.suite --assets assets.json --output runs/paired-1
python -m benchmarks.parity.history runs/paired-1/summary.json runs/history.json
```

Use a new output directory for each run. Select a subset or include the
longer diagnostic with `--tasks translation scoring audio mtp`. The suite
launches each profile in a fresh process with eager execution and offline
Hub access. It reuses the scoring and audio benchmarks. Translation uses
the 16 short English–German training pairs from the bundled WMT17 smoke
fixture as regression inputs. The timing includes request handling and
detokenization. Three uninstrumented passes must reproduce the traced text.
Token counts include generated stop tokens. MTP traces have no timing claim.

## Diagnose a decoding change

```bash
python -m benchmarks.parity.compare trace runs/paired-1/translation-{bf16,dense-int8}.json
python -m benchmarks.parity.compare scoring runs/paired-1/scoring-{fp32,fp16}.json
python -m benchmarks.parity.compare audio runs/paired-1/audio-{transformers,eole-batch-1}.json
```

The trace tool wraps the single-token and bulk greedy advances only during
a diagnostic request. It captures committed token IDs, target log probabilities,
strongest alternatives, margins, and offsets within each advance. It rejects
missing speculation or INT8 evidence. A zero margin means a tie at the precision
returned by the decoder. Scores are compared only up to the first changed token
in each prompt. Beyond that point, the models are conditioning on different
text. Prompt and token indices in JSON are zero-based. A length-only difference
reports the two lengths. Matching text alone cannot establish equal scores.

For a controlled draft-length comparison, supply the same one-line-per-prompt
file to all three runs. The tool applies a Qwen chat template with thinking
disabled by a completed empty thinking block.

```bash
export EOLE_TORCH_COMPILE=0
sed -n '2p;4,6p' benchmarks/parity/prompts.txt > early.txt
common=(--model "$QWEN38_MODEL" --limit 96 --prompts early.txt)
python -m benchmarks.parity.trace "${common[@]}" --mode greedy --output greedy.json
for n in 1 3; do
  python -m benchmarks.parity.trace "${common[@]}" --mode mtp --draft "$n" --output "mtp-$n.json"
  python -m benchmarks.parity.compare trace greedy.json "mtp-$n.json"
done
```

## History and automation

The history tool keeps 30 observations and compares each profile with the
median of up to three prior runs with matching environment, model, input
and settings. Initial review thresholds are a throughput loss above 5%,
a 0.5-point deterioration in WER or chrF, a 0.001 increase in maximum score
error, a five percentage point drop in acceptance or any loss in exact MTP
matches. These are investigation prompts. Recheck on an idle GPU before
attributing a change to the code. Use `--strict` to fail on flagged changes
and keep them out of history.

The [workflow](../../.github/workflows/parity.yml) uses `--strict` on main,
on Wednesday or manual dispatch. Set the repository variable `EOLE_PARITY_ASSETS`
to the absolute path of the assets JSON on a prepared self-hosted GPU runner
or the job fails. The runner needs the dependencies above, a CUDA toolkit and its
models already installed. It builds this checkout, runs translation, scoring
and audio, then restores history from a successful run. If no retained artifact
is available, a new series starts. Only aggregate summaries and history are
uploaded. Raw local reports contain text and local paths. Use public test inputs.

## Three-way decoding check

Use one dedicated GPU, the [registered MTP target](models.json) and a local
[DFlash2 drafter](../../recipes/qwen38/dflash2/README.md). Set MODEL and DRAFTER
to their directories. The coding pass uses the existing Codex cart and intervals
fixtures in a single turn. It requires aiohttp and Linux bubblewrap with user
namespaces enabled. The grader runs generated files only inside the recipe's
isolated test environment. Check that the sandbox works before interpreting
failures. This optional diagnostic runs separately from scheduled parity jobs.

```bash
set -e
export CUDA_VISIBLE_DEVICES=0 EOLE_TORCH_COMPILE=0 OMP_NUM_THREADS=4
for task in translation code; do
  inputs=(--prompts recipes/wmt17/smoke/test.en --references recipes/wmt17/smoke/test.de --limit 80)
  if [[ $task == code ]]; then inputs=(--code --limit 256 --stream-metrics); fi
  for mode in greedy mtp dflash2; do
    extra=()
    if [[ $mode == dflash2 ]]; then extra=(--drafter "$DRAFTER"); fi
    python -m benchmarks.parity.trace --model "$MODEL" --mode "$mode" --repeats 2 \
      "${inputs[@]}" "${extra[@]}" --output "$task-$mode.json"
    if [[ $mode != greedy ]]; then
      python -m benchmarks.parity.compare trace "$task-greedy.json" "$task-$mode.json"
    fi
  done
done
```

Check task regressions and first differing decisions before interpreting speed.
Each trace records the checkpoint hashes. DFlash2 uses the configured block
size minus one proposals. Timed passes must reproduce the captured text.
Peak allocated CUDA memory includes weights and excludes the separate streaming
pass. Stream medians cover the first nonblank chunk and the generation rate
between first and last token. The code check grades the captured output.
