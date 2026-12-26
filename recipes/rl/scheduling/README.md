# Choosing a meeting time with Qwen3.5-0.8B-Base

Can group relative policy optimization (GRPO) learn to schedule a meeting
when a program can check a proposed time, but the training set does not
specify a preferred answer? This experiment compares four ways to continue
from the same supervised checkpoint.

## Results

**GRPO beat filtered SFT when both methods had only a verifier after the
warm start.** With supplied answers, supervised training made the best
greedy decisions. For real calendars with enumerable constraints, a direct
solver can find valid slots exactly. This is a controlled learning task.

| Method | Learning rate | Greedy | Valid probability | Crowded greedy | Crowded valid probability |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | — | 23.78% | 22.33% | 8.24% | 8.63% |
| Common SFT warm start | 1e-5 | 80.76% | 69.59% | 67.15% | 45.36% |
| Single-answer SFT | 2e-6 | 99.92% | 93.13% | 95.87% | 72.68% |
| All-answer SFT | 2e-5 | 100.00% | 99.76% | 99.84% | 90.46% |
| Filtered SFT | 5e-6 | 89.45% | 89.24% | 57.47% | 57.08% |
| Filtered SFT at GRPO rate | 1e-6 | 97.49% | 96.80% | 79.31% | 77.82% |
| GRPO | 1e-6 | 98.95% | 98.85% | 90.33% | 89.69% |

Learning rate mattered. The development-selected comparison gave GRPO
a 9.49 percentage point lead over filtered SFT on greedy success. At the
same rate the gap narrowed to 1.46 points (paired calendar 95% interval
1.12 to 1.79). The corresponding crowded-calendar gap was 11.02 points
(9.74 to 12.31). GRPO won all five pairs against both filtered baselines,
and lost all five against both labeled baselines. With a single sampled
choice, GRPO also outperformed single-answer SFT in expectation on average.

See [per-seed scores, development trials and paired intervals](results.json).
All comparisons are specific to this task and these training budgets.
The small action space makes listing every valid answer unusually easy.

## What counts as a correct decision?

The model sees two lists of busy slots and chooses a starting letter from
A through O. The next letter must also be free for both people. For example,
if Alice is busy at A B C D E F and Bob at C D E F I J, G is valid because
G and H are both free. H fails because Bob is busy at I.

The primary test contains 2,048 unseen calendars with eight distinct busy
slots and at least two valid starts. Each person's list has six entries.
The stress test covers all 1,105 feasible unions with twelve busy slots,
one assignment to people per union. These may have just one valid start.
No permutation of a held-out busy-slot union appears in training.

[run.py](run.py) uses the Eole text path of the converted
[Qwen3.5-0.8B-Base checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68).
The decoder learns in BF16 with FP32 master weights. Embeddings, the output
projection and vision components stay frozen. Each legal slot label is a
single token. All methods use the same constrained softmax over labels,
including occupied slots. This measures a constrained scheduling decision.
It does not evaluate open-ended generation or instruction following.

## Controls

A common warm start uses 512 labeled calendars, 16 SFT updates and a
learning rate of 1e-5. Every continuation uses 2,048 new calendars in
matched order, batches of 32 and two updates per batch (128 total).

| Method | Feedback on each new calendar | Objective |
| --- | --- | --- |
| Single-answer SFT | One uniformly chosen valid start | Cross-entropy on the label |
| All-answer SFT | The full set of valid starts | Cross-entropy with a uniform distribution over valid starts |
| Filtered SFT | Eight samples checked by the verifier | Imitate the first accepted sample, skipping calendars with no success |
| GRPO | Eight samples checked by the verifier | Group-standardized binary rewards, clipped ratio with radius 0.2 |

The last two methods sample with replacement at temperature one. Both
reuse the samples for the second update. GRPO uses Eole's advantage and
clipped loss functions without reference KL. The one-step action space
lets us score all sampled actions with a single decoder pass per batch.
This is a dedicated training script, independent of the general-purpose
autoregressive trainer. The comparisons match prompts and update budgets.
They do not match compute or the amount of supervision between labeled
and verifier-only conditions.

Greedy success is the fraction of top choices that work. Valid probability
is the exact chance that one temperature-one draw works, summed over all
valid starts. The main measure is greedy success on the primary test.
We choose learning rates on 256 development calendars with seed 7 by
greedy success, breaking ties by valid probability. Final seeds 11, 22,
33, 44 and 55 vary order and sampling while keeping the warm start and
data fixed. We ran 11, 33 and 55 on a 5090 and 22 and 44 on a 4090.
Reported intervals resample paired calendars 10,000 times after averaging
seed-level differences per calendar. They describe calendar variation
conditional on these runs. The five seeds are not five independent test sets.

## Selection and limitations

We started with a one-slot task. After 512 labeled examples the common
SFT model solved 2,047 of 2,048 unseen cases. This left almost no room for
improvement, so we switched to the two-slot task and trained a separate
warm start from the original base weights.

The original grid (5e-6, 2e-5, 5e-5) put GRPO and single-answer SFT at
the lowest rate. At those settings, primary accuracy was 94.97% for GRPO
and 99.79% for single-answer SFT. We then added 1e-6 and 2e-6 to the grid,
and added the filtered-SFT control. The expanded comparison is exploratory.
The development split alone selected each rate. In a separate sensitivity
check we also ran filtered SFT at GRPO's selected rate. The same test
calendars are reused across comparisons. New tasks, templates and independent
warm starts would be needed to establish broader generalization.

## Reproduce

Start at the repository root with CUDA PyTorch, Eole training dependencies
and a BF16 GPU. The script runs the conditions sequentially on one visible
GPU. Use fresh directories. The original runs used Python 3.12 and PyTorch 2.15.0+cu132. Results
can vary with GPU and software.

```bash
python -m pip install -e '.[train]' 'fla-core==0.6.2'
source_dir=$(python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3.5-0.8B-Base",
    revision="dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    allow_patterns=["*.safetensors", "*.json", "*.txt"]))
PY
)
eole convert HF --model_dir "$source_dir" --output /tmp/qwen-base
CUDA_VISIBLE_DEVICES=0 bash recipes/rl/scheduling/experiment.sh /tmp/qwen-base /tmp/calendar
```

[report.py](report.py) writes the summary to standard output. The shell
script saves it in `summary.json`. Per-calendar choices use zero-based
letter indices. Saved weights are decoder-only state dictionaries for the
warm start and seed 11. Load them into the same converted model with
`model.decoder.load_state_dict(load_file(path))`.
