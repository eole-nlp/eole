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
universal speedup. See the [compilation guide](https://github.com/eole-nlp/eole/blob/main/TORCHCOMPILE_README.md)
for supported paths and diagnostic settings.

## First-run cost and the compile cache

Compilation dominates the first request of a process. On the Qwen3.8 27B INT4
recipe (RTX 5090, decoder-level mode 0) loading the weights takes about 8 s, and
the first decode adds:

| State | First decode |
|---|---:|
| Both caches empty | ~50 s |
| Caches warm, new process | ~14 s |
| Same process, second request | ~0.8 s |
| `EOLE_TORCH_COMPILE=0` (eager) | ~2 s |

Roughly 24 s of that is Inductor codegen and 30 s is Triton kernel compilation,
so the caches matter more than the compiler settings. Eole keeps the Inductor
cache in `$XDG_CACHE_HOME/eole/inductor/torch<version>` (`~/.cache/eole/...` when
`XDG_CACHE_HOME` is unset) and the Triton cache in `~/.triton/cache`.

Torch's own default for the Inductor cache is `$TMPDIR/torchinductor_<user>`,
which is tmpfs on most distributions: the 27B recipe leaves about 900 MB there,
that memory counts as RAM while it is resident, and a reboot, a tmp cleanup or a
new container discards it, so the next start pays the full compile again. Set
`TORCHINDUCTOR_CACHE_DIR` or `TRITON_CACHE_DIR` yourself to override either
location, or `EOLE_DISABLE_COMPILE_CACHE=1` to leave both at their defaults.

In Docker, mount the directory so it survives the container:

```bash
docker run -v eole-cache:/root/.cache/eole ... eole predict -c inference.yaml
```

The Inductor directory is keyed by the torch version, so upgrading torch
recompiles once and never mixes artifacts from two compilers. Compilation is
also worth skipping for one-shot short generations: `EOLE_TORCH_COMPILE=0` costs
about 10 % of decode throughput and saves about 48 s of startup.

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
