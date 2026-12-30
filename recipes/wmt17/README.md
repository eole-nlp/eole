# Train a Transformer for English–German translation

Start with a 600-step CPU run that builds a vocabulary, trains a model, translates
two held-out sentences, and scores the output. Then use the same workflow on
the WMT corpus with a GPU. Both runs train an encoder-decoder Transformer from
scratch.

English–German translation was one of the tasks used to introduce the Transformer
in [Attention Is All You Need](https://arxiv.org/abs/1706.03762). The paper used
WMT 2014. The larger run below uses the WMT17-hosted preprocessed English–German
corpus and evaluates on Newstest2016.

Both configurations use PyTorch Muon for hidden weight matrices and AdamW for
embeddings, the output projection, biases and normalization parameters. Muon uses
`match_rms_adamw` so both optimizers can share the learning-rate schedule.

With `training.optim: muon`, Eole automatically applies Kahan summation to
BF16 and FP16 matrices when `training.use_amp: false` and the compute dtype
is BF16 or FP16. This includes the full WMT17 recipe. The compensation
buffer carries the rounding error into the next update and costs two bytes
per matrix element. AMP and FP32 training use native PyTorch Muon. The
auxiliary AdamW updates stay unchanged.

To run an AdamW baseline from scratch, set `training.optim` to `adamw`.
See the [50K comparison](#adamw-and-muon-at-50k-steps) below. The earlier
[30K experiments](muon.md) used different data preparation and validation splits.

## Run the small example on CPU

In a fresh Python 3.12 environment, install a compatible CPU build of PyTorch
(`>=2.15.0,<2.17`) using the [PyTorch installer](https://pytorch.org/get-started/locally/).
Then clone Eole and install it from the repository root. The remaining commands
also run from that directory.

```bash
git clone https://github.com/eole-nlp/eole
cd eole
EOLE_SKIP_CUDA_BUILD=1 python -m pip install -e .
```

If you already installed Eole from a wheel, use the matching release of the
source tree for the configs and fixtures and skip the editable install.

Use a fresh output directory for each run. The bundled [English](smoke/train.en) and
[German](smoke/train.de) data consists of short example sentences. Each line in an English file corresponds to the same
line in its German partner. Training learns from the `train` pair, validation
checks progress using the `valid` pair, and final prediction reads `test.en`.

### 1. Learn subwords and build the vocabulary

```bash
export WMT17_RUN="$PWD/runs/wmt17-smoke"
export EOLE_TORCH_COMPILE=0
export OMP_NUM_THREADS=4
mkdir -p "$WMT17_RUN"
cat recipes/wmt17/smoke/train.en recipes/wmt17/smoke/train.de \
  | subword-nmt learn-bpe -s 64 > "$WMT17_RUN/codes"
eole build_vocab -c recipes/wmt17/smoke.yaml --n_sample -1 --num_threads 1
```

Byte-pair encoding (BPE) learns frequent character merges from both training
languages. The `codes` file defines how words split into subwords. Eole applies
those codes to the training text and counts the resulting pieces to create the
shared `vocab.txt`. Vocabulary and BPE learning use training data only.

### 2. Train and save a checkpoint

For Python training, see [train, monitor and resume from Python](python.md).
For the CLI workflow, run the following command.

```bash
eole train -c recipes/wmt17/smoke.yaml
```

[smoke.yaml](smoke.yaml) configures one encoder layer and one decoder layer.
The encoder uses self-attention to mix information across the English sentence.
The decoder attends to earlier German tokens and uses cross-attention to read
the encoder's output. Sinusoidal position encodings tell both stacks about word
order. During training, the decoder learns to predict the next reference token
given earlier reference tokens.

Look for step 600 in the log and `$WMT17_RUN/model/step_600` on disk. The model
directory also links to the latest saved checkpoint.

### 3. Translate the held-out sentences and score them

```bash
eole predict --model_path "$WMT17_RUN/model/step_600" \
  --src recipes/wmt17/smoke/test.en --output "$WMT17_RUN/test.hyp.de" \
  --beam_size 2 --max_length 20 --compute_dtype fp32
paste recipes/wmt17/smoke/test.en "$WMT17_RUN/test.hyp.de" recipes/wmt17/smoke/test.de
sacrebleu recipes/wmt17/smoke/test.de --input "$WMT17_RUN/test.hyp.de" \
  --tokenize none --metrics bleu chrf
```

The saved transforms apply BPE to the input and join the output subwords.
Beam search keeps the best partial German sequences as the decoder generates.
Expect one generated line per input and a score report. BLEU compares word
sequences, while chrF compares character sequences. The three columns show
English input, generated German, and reference German. Check the wording
as well as the score. For example, the model may learn the form of a sentence
while substituting the wrong color. Two hand-written examples exercise the
pipeline and are too few to measure translation quality.

## Train on the WMT corpus

The full run needs a BF16-capable NVIDIA GPU and several GB for data plus
checkpoint storage. It uses the [WMT17 preprocessed parallel data](https://www.statmt.org/wmt17/translation-task.html).
The preparation script downloads English and German training text and the
development archive over HTTPS. It sets aside Newstest2014 for
validation and Newstest2016 for testing. It learns 32,000 shared BPE merges from
the training text.
After building the vocabulary, run the shuffle command **once**. It applies
the same permutation to both languages with seed 1234. Training uses four
workers and fixed buckets of 262,144
examples. Reuse the prepared files to keep the same global order.

```bash
export WMT17_RUN="$PWD/runs/wmt17-full"
export EOLE_TORCH_COMPILE=0
bash recipes/wmt17/prepare_wmt_ende_data.sh
eole build_vocab -c recipes/wmt17/wmt17_ende_bpe.yaml --n_sample -1 --num_threads 4
python recipes/wmt17/shuffle_pairs.py "$WMT17_RUN"
eole train -c recipes/wmt17/wmt17_ende_bpe.yaml
```

The [full training config](wmt17_ende_bpe.yaml) uses six encoder and six decoder
layers, 16 attention heads, a 1,024-wide model, and sinusoidal positions.
It uses the Noam learning-rate schedule with warmup, label smoothing, and
token-based batching. The config trains for 50,000 optimizer steps on one GPU
and saves a checkpoint every 5,000 steps. Adjust `training.keep_checkpoint`
if you need to limit disk usage. If VRAM is limited, reduce
`training.batch_size` and adjust `training.accum_count` to change how many
microbatches contribute to each optimizer update.

### Resume an indexed run

With the defaults (`indexed_dataset: true`, `resume_mode: auto` and
`reset_optim: none`), set just `train_from` in the existing training section
and rerun the training command. Keep the original data files and worker
count. Use a fresh output directory if later checkpoints already exist.

```yaml
training:
    train_from: "${WMT17_RUN}/model/step_40000"
```

Each worker seeks to the start of its saved bucket, repeats the same shuffle
and skips the minibatches already consumed. Prefetch does not advance the
saved position. One training process can use zero or more data workers.
Changing their number changes the shards. Input hashes are checked at
startup. GPU kernels can still introduce numerical differences.

Indexing covers one local line-based corpus, either parallel translation
files or a decoder-only source file. Supported preprocessing includes
plain text, length filtering and deterministic local tokenizers. Streaming,
mixed corpora and distributed jobs do not use these indices.

With an older checkpoint lacking an index, automatic mode starts data
iteration from the beginning. Set `resume_mode: exact` to require recovery
or `resume_mode: restart` to deliberately start data iteration over.
Set `indexed_dataset: false` to disable indexing.

### Evaluate a saved checkpoint

```bash
eole predict --model_path "$WMT17_RUN/model/step_50000" \
  --src "$WMT17_RUN/test.en" --output "$WMT17_RUN/test.hyp.de" \
  --beam_size 5 --batch_size 4096 --batch_type tokens --gpu_ranks 0
sacrebleu "$WMT17_RUN/test.de" --input "$WMT17_RUN/test.hyp.de" \
  --tokenize none --metrics bleu chrf
```

The release supplies tokenized, truecased text. The scoring commands use
`--tokenize none` to match that preprocessing. Save SacreBLEU's signature with
the score and use validation data when tuning settings. The paper's published
scores use a different test set.

## AdamW and Muon at 50K steps

Both runs used the same 5,852,458 shuffled sentence pairs, vocabulary and seed
(1234) on an RTX 5090. The full recipe defaults to Muon with Kahan compensation.
For the baseline, install `torch-optimi` and set `training.optim: adamw`.
Optimi also used Kahan compensation in this pure BF16 run. Both used
`use_amp: false`, LayerNorm epsilon 1e-5, a Noam multiplier of 2, 4,000 warmup
steps, 5,000-token microbatches and 10 accumulation steps. The runs used four
workers, prefetch factor 400 and fixed 262,144-example buckets.

The table reports every other 5K checkpoint. Newstest2014 (3,003 pairs) is
the validation set for BLEU, perplexity and token accuracy. Newstest2016
(2,999 pairs) uses the beam-5 command above and case-sensitive SacreBLEU
2.6.0 with `tok:none`. Scores are for individual checkpoints from one seed.

For both sets we scored beam-5 translations using native Eole FP16 checkpoints.
[COMETKiwi23-XL](https://huggingface.co/eole-nlp/wmt23-cometkiwi-da-xl-eole-fp16)
uses the English source and German translation.
[XCOMET-XXL](https://huggingface.co/eole-nlp/xcomet-xxl-eole-fp16)
also uses the German reference. We applied Moses detokenization to all
three inputs and averaged the sentence scores. Higher is better for both.

| Step | Optimizer | BLEU 2014 | Validation PPL | Validation accuracy (%) | BLEU 2016 | COMETKiwi23-XL 2016 | XCOMET-XXL 2016 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | AdamW | 25.72 | 15.99 | 68.06 | 32.48 | 0.6210 | 0.8849 |
| 10K | Muon + Kahan | 26.22 | 15.49 | 68.63 | 32.77 | 0.6323 | 0.8919 |
| 20K | AdamW | 27.34 | 14.16 | 70.18 | 33.76 | 0.6526 | 0.9028 |
| 20K | Muon + Kahan | 28.30 | 13.79 | 70.71 | 34.10 | 0.6626 | 0.9060 |
| 30K | AdamW | 28.10 | 13.42 | 71.02 | 34.12 | 0.6592 | 0.9066 |
| 30K | Muon + Kahan | 28.60 | 13.18 | 71.49 | 35.05 | 0.6762 | 0.9150 |
| 40K | AdamW | 28.56 | 13.10 | 71.53 | 34.62 | 0.6706 | 0.9128 |
| 40K | Muon + Kahan | 29.00 | 12.93 | 71.80 | 34.91 | 0.6784 | 0.9148 |
| 50K | AdamW | 28.79 | 12.84 | 71.81 | 34.76 | 0.6787 | 0.9175 |
| 50K | Muon + Kahan | 29.36 | 12.71 | 72.18 | 35.00 | 0.6828 | 0.9187 |

Muon led at each reported step. At 50K the gains were 0.57 validation BLEU
and 0.24 test BLEU. Validation BLEU kept improving after 30K, while the
highest reported Muon test score was 35.05 at 30K.

The Muon run stopped after step 47,100. These experiments predate indexed
checkpoints. For the 50K row we restored the 45K checkpoint and replayed
450,000 minibatches on CPU to recover the data position. All 450 logged
sentence counts and nine corpus indices matched. A separate continuation
that restarted the dataset at the beginning scored 29.48 and 34.95 BLEU,
with validation perplexity 12.72 and accuracy 72.26%.

### Newstest2014 with beam search

The original validation log retained BLEU but no translations. We decoded
the same checkpoints again with beam 5 and 4,096-token batches. The BLEU
scores below use the same translations as the two neural metrics.

| Step | Optimizer | BLEU 2014 (beam 5) | COMETKiwi23-XL 2014 | XCOMET-XXL 2014 |
| ---: | :--- | ---: | ---: | ---: |
| 10K | AdamW | 25.86 | 0.6347 | 0.8891 |
| 10K | Muon + Kahan | 26.50 | 0.6494 | 0.8965 |
| 20K | AdamW | 27.33 | 0.6684 | 0.9071 |
| 20K | Muon + Kahan | 28.09 | 0.6815 | 0.9122 |
| 30K | AdamW | 28.20 | 0.6782 | 0.9133 |
| 30K | Muon + Kahan | 28.89 | 0.6950 | 0.9200 |
| 40K | AdamW | 28.59 | 0.6869 | 0.9172 |
| 40K | Muon + Kahan | 28.96 | 0.6959 | 0.9226 |
| 50K | AdamW | 28.78 | 0.6937 | 0.9231 |
| 50K | Muon + Kahan | 29.38 | 0.7052 | 0.9260 |

The older [WMT17 settings and results](https://github.com/eole-nlp/eole/tree/282528e25acbb2dacdd0ee1a8e319d88f06a0798/recipes/wmt17)
and WMT22 prompting experiments remain available in Git history.
[WMT22 Tower/Mistral](https://github.com/eole-nlp/eole/tree/282528e25acbb2dacdd0ee1a8e319d88f06a0798/recipes/wmt22_with_TowerInstruct-Mistral) ·
[WMT22 Tower/Llama 2](https://github.com/eole-nlp/eole/tree/282528e25acbb2dacdd0ee1a8e319d88f06a0798/recipes/wmt22_with_TowerInstruct-llama2) ·
[WMT22 Llama 3.1](https://github.com/eole-nlp/eole/tree/282528e25acbb2dacdd0ee1a8e319d88f06a0798/recipes/wmt22_with_llama3.1)
