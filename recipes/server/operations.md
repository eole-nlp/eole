# Operating the inference API

Use one Eole process per GPU with one preloaded model for predictable memory use.
Start from the [conversion instructions](README.md#download-and-convert). The
[bounded example](serve.bounded.yaml) is a starting point for interactive chat.
Run from the repository root with `EOLE_MODEL_DIR` set.

```bash
export EOLE_DRAIN_FILE="$PWD/.eole-drain"
eole serve -c recipes/server/serve.bounded.yaml --check-config &&
eole serve -c recipes/server/serve.bounded.yaml --host 127.0.0.1 --port 5000
```

Set the marker path in both the server and operator shells. Use a location
writable only by the operator. Give each replica a separate marker.
Keep the listener private. At the proxy, allow only required inference routes,
authenticate callers, limit per-client rates and upload sizes, and disable SSE
buffering. Restrict access to the browser workspace, model administration,
probes and metrics. Review log retention because the server can log prompts
and generated text.

## Choose a profile

| Workload | Starting configuration | What to watch |
| --- | --- | --- |
| Interactive chat | Bounded example, four concurrent requests, one item per batch | First chunk latency and 429 rate |
| Batched translation | Start with the same limits, increase model `config.batch_size` to four and send compatible settings to `/infer` | Queue time, batch throughput and peak GPU memory |
| Continuous Responses | Dedicated continuous model, set `serving.max_in_flight` at or below `continuous.max_pending` for conservative burst admission | Scheduler saturation and failed stream events |

These are process-local limits. A second worker has its own counters, queues
and GPU weights. When switching between multiple models, explicitly use
`model_policy: single` to serialize API and workspace access, or `keep_loaded`
if all models fit in memory.

## Admission and deadlines

The top-level `serving` mapping applies to POST requests for native inference,
Chat Completions, Messages, token counting, Responses and their protocol
aliases. The browser workspace has separate scheduling. Health and metrics
remain accessible under load.

| Option | Default | Meaning |
| --- | --- | --- |
| `max_in_flight` | 64 | Shared limit including uploads, model waits and streaming responses |
| `max_request_bytes` | disabled | Maximum actual body bytes, including chunked uploads. Bodies are buffered before parsing when enabled. |
| `request_timeout` | disabled | Seconds from admission, including queueing, generation and response delivery |
| `queue_timeout` | disabled | Seconds until dispatch to the standard batch executor, including batch formation. Streaming and continuous requests use the overall deadline. |
| `metrics` | false | Enable the Prometheus text endpoint at `GET /metrics` |
| `drain_file` | disabled | Path whose existence makes the replica unavailable for new API requests |

Limits must be positive. The shared gate rejects excess work with 429 and
draining replicas return 503. Both include `Retry-After`. The existing
[per-model queues](README.md#limit-pending-requests) still apply. Use bounded
retries with jitter. Reduce the payload for 413. Size context and generation
limits separately because byte count does not determine GPU memory use.

A deadline before response headers returns 504. After SSE starts, watch for
an error event or a truncated stream. Avoid replaying partially delivered
output automatically. Cancellation is cooperative. An active forward, cold
load or worker cleanup can outlive the deadline. A cancelled batch member's
result is discarded while the remaining members continue. Proxy timeouts and
shutdown grace periods should allow time for cleanup.

## Drain a replica

1. Run `touch "$EOLE_DRAIN_FILE"`. Check that `/ready` returns 503 while
   `/health` stays at 200. Remove the replica from routing.
2. Watch `eole_requests_active` and `eole_requests_queued` return to zero.
   These describe HTTP work and queue entries. A GPU forward may still be
   finishing. Stop any independent workspace jobs separately.
3. Send SIGTERM and wait for application shutdown. Before returning a replica
   to service, remove the marker and check `/ready` for 200.

## Measure a deployment

Install `httpx` on the load generator. Warm the model first. Try the steady
run, then deliberately exceed capacity on an isolated replica.

```bash
python benchmarks/serving/load.py --url http://127.0.0.1:5000 --model qwen3.5-0.8B --clients 2 --seconds 60
python benchmarks/serving/load.py --url http://127.0.0.1:5000 --model qwen3.5-0.8B --clients 7 --seconds 60 --disconnect --allow-overload
```

The closed-loop client alternates JSON and SSE, optionally closing some
streams after the first choice. It reports client-side latency for successful
completions, counts failures by mode, and sends a final recovery request.
Requests already started can extend the run. Exit status is nonzero for
unexpected outcomes, zero completions or failed recovery. For endurance
testing increase `--seconds` to 3600 or longer and sample GPU memory and
process RSS separately. Compare the same model, prompts, token budget and
hardware across runs.

Scrape `/metrics` throughout. Use `eole_requests_total` by `route` and
`outcome` for overload, timeout and disconnect rates. HTTP success can still
contain a protocol-level failure. Compare `eole_request_duration_seconds`
(admitted HTTP requests), `eole_batch_queue_seconds` (dispatched requests)
and `eole_stream_first_chunk_seconds` (stream worker start to first nonempty
engine chunk). The latter excludes request parsing and may include a
non-streaming Responses request that uses an internal stream. Queue depth
excludes executor work and can include cancelled entries awaiting collection.
