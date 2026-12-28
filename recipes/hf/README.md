# Run a supported Hugging Face model directly

Install Eole in a CUDA-enabled PyTorch environment using the
[installation guide](../../README.md#installation), then run from the repository root:

```bash
eole predict -c recipes/hf/predict.yaml
```

This YAML points `model_path` at `Qwen/Qwen3.5-0.8B` rather than a local Eole
checkpoint. Eole resolves supported HF architecture/configuration, downloads
the required files, and loads weights without a separate `eole convert HF`
step. First run needs network access and model-storage space. The response is
saved to `/tmp/eole-hf-output.txt`.

Run `eole predict -c recipes/hf/predict.yaml --check-config` to check local
paths and runtime settings before downloading weights. The check exits with
an error if it finds an issue such as an unset path variable or an unavailable
requested GPU. Hub access, memory fit, and kernel execution are checked during
the actual run.

The bundled prompt is already formatted for Qwen chat, including Eole's newline
marker and an empty thinking block. Change the prompt format when switching
model families; `eole predict` does not turn arbitrary plain text into a chat
conversation automatically. Use the [server recipe](../server/README.md) when
you want message-based input and chat-template application.

Support is limited to architectures and quantization layouts implemented by
Eole, not arbitrary Transformers models. Gated models require HF authentication
(`hf_token` in the inference configuration, or your normal HF login). Avoid
committing credentials. For reusable/offline Eole artifacts or custom conversion
options, use `eole convert HF` as shown in the server recipe.

The YAML is schema-checked; actual model download and GPU generation remain
hardware/network-dependent. For native Qwen3.8 MTP use the dedicated
[MTP recipe](../qwen38/README.md), which checks saved MTP tensors explicitly.

## Pin a checkpoint

Pass a full, lowercase 40-character Hub commit SHA as `--revision` to
`eole predict` or `eole convert HF`. For example, to use the snapshot from
the [model validator](../model-validator/README.md):

```bash
eole predict -c recipes/hf/predict.yaml \
  --revision 2fc06364715b967f1860aea9cf38778875588b17
```

Prediction accepts this option for one remote model with the Eole engine.
Use a fresh output directory for each conversion. For a pre-converted
Eole repository, Eole records the commit and expected weight shards under
`~/.cache/eole/hf/<owner>--<model>/.eole-snapshots/`. It checks the
configuration, vocabulary and every Safetensors header before reusing a
snapshot offline. These checks detect missing or truncated shards, but do
not verify the contents of every tensor.

Older Eole caches have no shard inventory. The first lookup by Hub ID may
need network access and enough space for another copy. You can still pass
a known complete local checkpoint directory directly, without `--revision`.
Unpinned requests reuse the cached default snapshot. Supply a new commit
SHA to select another revision.

## Troubleshooting Hub resolution

Errors identify the repository, revision and failed step. For a gated model,
request access and use a token from the approved account. A missing repository
can also mean the account cannot see a private model. For a missing revision,
check the full commit SHA against the repository history.

If an offline lookup reports an invalid cache, reconnect and retry so Eole can
refresh the snapshot. Prediction can also try the Transformers cache when Hub
metadata is unavailable. The server and translation API require converted Eole
checkpoints. Silero, COMET and MetricX check the model architecture before
downloading weights.
