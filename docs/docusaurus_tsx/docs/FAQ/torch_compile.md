# Compile inference with torch.compile

Set compilation environment variables before importing Eole or launching a run:

```bash
export EOLE_TORCH_COMPILE=1
export EOLE_COMPILE_MODE=2
eole predict -c inference.yaml
```

| Mode | Compilation boundary | CUDA graphs |
|---|---|---|
| `0` | Decoder | Enabled where supported |
| `1` | Decoder | Disabled |
| `2` | Decoder layers | Enabled where supported |
| `3` | Decoder layers | Disabled |

Compilation and warmup latency vary with model, backend, shapes, and hardware.
Measure cold setup separately from warm generation; compilation is not a
universal speedup. See the [compilation guide](https://github.com/eole-nlp/eole/blob/main/docs/TORCHCOMPILE_README.md)
for supported paths and diagnostic settings.

## First-run cost and the compile cache

Compilation dominates the first request of a process. On the Qwen3.8 27B INT4
recipe (RTX 5090, decoder-level mode 0) loading the weights takes about 8 s, and
the first decode adds:

| State | First decode |
|---|---:|
| `EOLE_TORCH_COMPILE=1`, both caches empty | ~89 s |
| `EOLE_TORCH_COMPILE=1`, caches warm, new process | ~14 s |
| `EOLE_TORCH_COMPILE=1`, same process, second request | ~0.8 s |
| `EOLE_TORCH_COMPILE=0`, Triton cache empty | ~45 s |
| `EOLE_TORCH_COMPILE=0`, Triton cache warm | ~2 s |

Triton kernel compilation is the larger single share (about 42 s) and it is paid
even with compilation turned off, so the cache location matters more than the
compiler settings. Inductor adds about 44 s on a cold cache and about 12 s per
process once warm.

Both caches live in one directory eole owns:

| Cache | Location |
|---|---|
| Inductor graphs | `$XDG_CACHE_HOME/eole/inductor/torch<version>` |
| Triton kernels | `$XDG_CACHE_HOME/eole/triton/triton<version>` |

`~/.cache/eole/...` when `XDG_CACHE_HOME` is unset. The library defaults are
worse for a container: Triton uses `$TRITON_HOME/.triton`, and Inductor uses
`$TMPDIR/torchinductor_<user>`, which is tmpfs on most distributions — the 27B
recipe leaves about 900 MB there, that memory counts as RAM while it is
resident, and a reboot, a tmp cleanup or a new container discards it.

Because both caches sit under the same root, one mount keeps a container warm:

```bash
docker run -v eole-cache:/root/.cache/eole ... eole predict -c inference.yaml
```

`TRITON_HOME`, `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` still win when
you set them yourself, and `EOLE_DISABLE_COMPILE_CACHE=1` leaves both libraries
at their defaults. If the eole directory cannot be written — a read-only
container, a cache root on a read-only mount, an ancestor the process is not
allowed to search — eole leaves the variables unset rather than pointing the
compilers at an unusable path, and importing eole never fails because of it.

The directories are keyed by the torch and Triton versions, so an upgrade
recompiles once instead of mixing artifacts from two compilers. Moving Triton
out of `~/.triton` costs one extra JIT pass the first time you upgrade to this
behaviour.

For one-shot short generations, `EOLE_TORCH_COMPILE=0` skips the per-process
part of that: about 12 s of startup for about 10 % of decode throughput, on top
of the Triton cache you want either way.

## Python inference API

```python
from eole.config.run import PredictConfig
from eole.inference_engine import InferenceEnginePY

config = PredictConfig(
    model_path="/path/to/converted/model",
    src="dummy",
    gpu_ranks=[0],
    compute_dtype="bf16",
    beam_size=1,
    top_k=1,
)
engine = InferenceEnginePY(config)
try:
    scores, estimates, predictions = engine.infer_list(["Hello, world!"])
    print(predictions[0][0])
    # Streaming takes one string and yields decoded text chunks.
    for chunk in engine.infer_list_stream("Hello, world!"):
        print(chunk, end="", flush=True)
finally:
    engine.terminate()
```

Use the model's expected chat template for chat prompts. The example demonstrates
the return contract; it does not download the placeholder model path.
