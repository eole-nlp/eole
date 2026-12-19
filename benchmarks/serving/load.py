"""Closed-loop mixed chat load with deliberate disconnects and a recovery probe."""

import argparse
import asyncio
from collections import Counter
import json
from math import ceil, isfinite
from time import monotonic

import httpx


async def request(client, args, mode):
    body = dict(
        model=args.model,
        messages=[{"role": "user", "content": "Count from one to one hundred in words."}],
        stream=mode != "json",
        max_tokens=args.tokens,
        temperature=0,
    )
    try:
        async with client.stream("POST", "/v1/chat/completions", json=body) as response:
            if response.status_code != 200:
                return str(response.status_code)
            if mode == "json":
                await response.aread()
                return "ok" if response.json().get("choices") else "invalid"
            seen = False
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    return "ok" if seen else "invalid"
                event = json.loads(payload)
                if "error" in event:
                    return "stream_error"
                if event.get("choices"):
                    seen = True
                    if mode == "disconnect":
                        return "disconnected"
            return "truncated"
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        return type(exc).__name__


async def run(args):
    outcomes = Counter()
    latency = []
    modes = ["json", "stream"] + (["disconnect"] if args.disconnect else [])
    limits = httpx.Limits(max_connections=args.clients)
    async with httpx.AsyncClient(base_url=args.url, timeout=args.timeout, limits=limits) as client:
        start = monotonic()

        async def worker(index):
            while monotonic() - start < args.seconds:
                mode = modes[index % len(modes)]
                before = monotonic()
                result = await request(client, args, mode)
                outcomes[f"{mode}/{result}"] += 1
                if result == "ok":
                    latency.append(monotonic() - before)
                elif result != "disconnected":
                    await asyncio.sleep(0.25)
                index += 1

        await asyncio.gather(*(worker(i) for i in range(args.clients)))
        elapsed = monotonic() - start
        recovery = await request(client, args, "json")
    latency.sort()
    report = dict(
        elapsed_seconds=round(elapsed, 3),
        clients=args.clients,
        outcomes=dict(outcomes),
        successful_requests_per_second=round(len(latency) / elapsed, 3),
        latency_seconds={f"p{p}": round(latency[ceil(len(latency) * p / 100) - 1], 3) for p in (50, 95, 99) if latency},
        recovery=recovery,
    )
    print(json.dumps(report, indent=2))
    allowed = {"ok", "disconnected"}
    if args.allow_overload:
        allowed.add("429")
    return int(recovery != "ok" or not latency or any(k.split("/")[1] not in allowed for k in outcomes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--clients", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--disconnect", action="store_true", help="Include clients that close after the first choice")
    parser.add_argument("--allow-overload", action="store_true", help="Accept HTTP 429 during the load phase")
    args = parser.parse_args()
    if any(v <= 0 or not isfinite(v) for v in (args.clients, args.seconds, args.tokens, args.timeout)):
        parser.error("numeric options must be positive and finite")
    raise SystemExit(asyncio.run(run(args)))
