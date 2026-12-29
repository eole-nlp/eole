"""Process-local HTTP admission, deadlines, draining and low-cardinality metrics."""

import asyncio
from collections import Counter
from contextvars import ContextVar
import os
from pathlib import Path
from time import monotonic

from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

ROUTES = {
    "/infer": "native",
    "/ui/transcribe": "native",
    "/v1/chat/completions": "chat",
    "/openai/chat/completions": "chat",
    "/v1/messages": "messages",
    "/anthropic/v1/messages": "messages",
    "/v1/messages/count_tokens": "messages",
    "/anthropic/v1/messages/count_tokens": "messages",
    "/v1/responses": "responses",
}
current_traffic = ContextVar("current_traffic", default=None)


class ServingOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    max_in_flight: int = Field(default=64, gt=0)
    max_request_bytes: int | None = Field(default=None, gt=0)
    request_timeout: float | None = Field(default=None, gt=0)
    queue_timeout: float | None = Field(default=None, gt=0)
    drain_file: str | None = Field(default=None, min_length=1)
    metrics: bool = False


class Histogram:
    bounds = (0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 300)

    def __init__(self):
        self.buckets = Counter()
        self.total = 0.0
        self.count = 0

    def observe(self, seconds):
        self.total += seconds
        self.count += 1
        for bound in self.bounds:
            if seconds <= bound:
                self.buckets[bound] += 1

    def lines(self, name):
        yield f"# TYPE {name} histogram"
        for bound in self.bounds:
            yield f'{name}_bucket{{le="{bound}"}} {self.buckets[bound]}'
        yield f'{name}_bucket{{le="+Inf"}} {self.count}'
        yield f"{name}_sum {self.total}"
        yield f"{name}_count {self.count}"


class Traffic:
    """All updates occur on the serving event loop. Never label metrics with user input."""

    def __init__(self, **options):
        self.options = ServingOptions(**options)
        path = self.options.drain_file
        self.marker = Path(os.path.expandvars(path)) if path else None
        self.stopping = False
        self.active = 0
        self.finished = Counter()
        self.duration = Histogram()
        self.queue_wait = Histogram()
        self.first_chunk = Histogram()

    @property
    def draining(self):
        return self.stopping or (self.marker is not None and self.marker.exists())

    def metrics(self, models):
        queued = 0
        for model in models.values():
            queued += model.request_queue.qsize()
            continuous = getattr(model.engine, "continuous", None)
            if continuous is not None:
                queued += continuous.queue.qsize()
        lines = []
        for name, value in (
            ("requests_active", self.active),
            ("requests_queued", queued),
            ("draining", int(self.draining)),
            ("max_in_flight", self.options.max_in_flight),
        ):
            lines.extend([f"# TYPE eole_{name} gauge", f"eole_{name} {value}"])
        lines.append("# TYPE eole_requests_total counter")
        for (route, outcome), count in sorted(self.finished.items()):
            lines.append(f'eole_requests_total{{route="{route}",outcome="{outcome}"}} {count}')
        lines.extend(self.duration.lines("eole_request_duration_seconds"))
        lines.extend(self.queue_wait.lines("eole_batch_queue_seconds"))
        lines.extend(self.first_chunk.lines("eole_stream_first_chunk_seconds"))
        return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


def error_response(route, status, message):
    headers = {"Retry-After": "1"} if status in (429, 503) else {}
    if route == "native":
        return JSONResponse({"detail": message}, status, headers=headers)
    kind = {429: "rate_limit_error", 503: "overloaded_error", 504: "timeout_error", 413: "request_too_large"}[status]
    body = {"error": {"type": kind, "message": message}}
    if route == "messages":
        body["type"] = "error"
    return JSONResponse(body, status, headers=headers)


class TrafficMiddleware:
    """Admit before model locks or body parsing and hold until streaming cleanup finishes."""

    def __init__(self, app, server):
        self.app = app
        self.server = server

    async def __call__(self, scope, receive, send):
        route = ROUTES.get(scope.get("path", "").rstrip("/"))
        if scope["type"] != "http" or scope.get("method") != "POST" or not route:
            return await self.app(scope, receive, send)
        traffic = self.server.traffic
        if traffic.draining:
            traffic.finished[route, "draining"] += 1
            return await error_response(route, 503, "Server is draining")(scope, receive, send)
        if traffic.active >= traffic.options.max_in_flight:
            traffic.finished[route, "overload"] += 1
            return await error_response(route, 429, "Server request limit reached")(scope, receive, send)
        traffic.active += 1
        start = monotonic()
        token = current_traffic.set(traffic)
        outcome = "error"
        try:
            outcome = await self.dispatch(scope, receive, send, route, traffic.options)
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            current_traffic.reset(token)
            traffic.active -= 1
            traffic.duration.observe(monotonic() - start)
            traffic.finished[route, outcome] += 1

    async def dispatch(self, scope, receive, send, route, options):
        started = complete = streaming = False
        status = 500
        body_done = asyncio.Event()
        disconnected = asyncio.Event()

        async def watch():
            # Never race Starlette for the request body. After its last frame,
            # this task owns receive even when the handler never reads again.
            await body_done.wait()
            while (await receive())["type"] != "http.disconnect":
                pass
            disconnected.set()

        async def read():
            if body_done.is_set():
                await disconnected.wait()
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected.set()
            elif not message.get("more_body", False):
                body_done.set()
            return message

        async def write(message):
            nonlocal status, started, complete, streaming
            if message["type"] == "http.response.start":
                status = message["status"]
                streaming = any(
                    k.lower() == b"content-type" and v.startswith(b"text/event-stream")
                    for k, v in message.get("headers", [])
                )
                started = True
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                complete = True

        async def serve():
            if options.max_request_bytes is None:
                return await self.app(scope, read, write)
            # Enforce the limit on actual bytes, including chunked uploads.
            data = bytearray()
            while not body_done.is_set():
                message = await read()
                if disconnected.is_set():
                    return
                chunk = message.get("body", b"")
                if len(data) + len(chunk) > options.max_request_bytes:
                    return await error_response(route, 413, "Request too large")(scope, read, write)
                data.extend(chunk)

            async def replay():
                nonlocal data
                if data is not None:
                    body = bytes(data)
                    data = None
                    return {"type": "http.request", "body": body}
                return await read()

            await self.app(scope, replay, write)

        worker = asyncio.create_task(serve())
        listener = asyncio.create_task(watch())
        try:
            done, _ = await asyncio.wait(
                (worker, listener), timeout=options.request_timeout, return_when=asyncio.FIRST_COMPLETED
            )
            if worker in done or complete:
                await worker
                if disconnected.is_set() and not complete:
                    return "cancelled"
                return {429: "overload", 504: "timeout", 413: "too_large"}.get(status, f"{status // 100}xx")
            if listener in done:
                await listener
                return "cancelled"
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            # A stalled reader must not hold admission during error delivery.
            try:
                async with asyncio.timeout(1):
                    if not started:
                        await error_response(route, 504, "Request deadline exceeded")(scope, receive, send)
                    elif not complete and not disconnected.is_set():
                        error = error_response(route, 504, "Request deadline exceeded")
                        body = b"event: error\ndata: " + error.body + b"\n\n" if streaming else b""
                        await send({"type": "http.response.body", "body": body})
            except (TimeoutError, OSError):
                pass
            return "timeout"
        finally:
            for task in (listener, worker):
                if not task.done():
                    task.cancel()
            await asyncio.gather(listener, worker, return_exceptions=True)
