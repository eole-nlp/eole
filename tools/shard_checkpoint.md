# Repack Eole weights for serving

This offline prototype takes one complete, flat Eole checkpoint directory.
Use a fixed training step or a converted model. Stop writes to the source
while repacking. Choose a new output directory outside the source and allow
space for a full copy.

```bash
python tools/shard_checkpoint.py "$EOLE_MODEL_DIR/qwen3.5-0.8B" \
    "$EOLE_MODEL_DIR/qwen-sharded" --max-shard-mib 256
```

Set the server model path to the new directory and check the configuration
and a sample prediction before changing traffic. The target covers tensor
payload bytes per file. Headers add overhead, and each tensor stays intact,
so one large embedding can exceed the target. Weight files are written in
a temporary sibling directory before publication. Duplicate keys fail the
conversion. Eole discovers the new files by their `model.*.safetensors` names.

The tool copies top-level assets (including optimizer files), follows file
symlinks, skips the download cache and stale Hugging Face weight index, and
rejects other directories. It leaves configuration paths unchanged. Verify
external tokenizer and transform paths before moving the copy to another
host. Safetensors file metadata is not carried over.

Use this with Eole inference loaders that support multiple shards. Keep the
original for workflows that open only `model.00.safetensors`, including
model averaging. Training saves, optimizer partitioning and distributed
checkpointing are unchanged.
