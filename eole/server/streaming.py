"""Bridge blocking inference into async API handlers with worker cleanup."""

import asyncio
import threading
from contextlib import asynccontextmanager
from time import monotonic

import anyio

from eole.server.traffic import current_traffic


@asynccontextmanager
async def inference_stream(
    engine, prompt, settings, generation_stats=None, cancel_event=None, preserve_special_tokens=False
):
    """Yield an async chunk iterator and drain its worker when the consumer exits.

    Disconnects signal cooperative cancellation and drain the worker before
    releasing request-local state. Callers may supply a shared cancellation
    event for multi-segment jobs; completed segments leave it unset.
    The engine's persistent single-worker pool still owns inference scheduling.
    """
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()
    # Reserve space before scheduling callbacks on the event loop. Bounding
    # only the asyncio queue still lets a fast producer flood the callback list.
    available = threading.BoundedSemaphore(32)
    started = monotonic()
    cancelled = threading.Event()
    cancel_event = cancel_event if cancel_event is not None else threading.Event()
    completed = False

    def produce():
        try:
            kwargs = {"settings": settings, "cancel_event": cancel_event}
            if generation_stats is not None:
                kwargs["generation_stats"] = generation_stats
            if preserve_special_tokens:
                kwargs["preserve_special_tokens"] = True
            for chunk in engine.infer_list_stream(prompt, **kwargs):
                while not cancelled.is_set():
                    if available.acquire(timeout=0.05):
                        loop.call_soon_threadsafe(queue.put_nowait, chunk)
                        break
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    async def chunks():
        nonlocal completed
        traffic = current_traffic.get()
        while True:
            item = await queue.get()
            if item is None:
                completed = True
                return
            if isinstance(item, Exception):
                raise item
            available.release()
            if traffic is not None and item:
                traffic.first_chunk.observe(monotonic() - started)
                traffic = None
            yield item

    worker = loop.run_in_executor(None, produce)
    try:
        yield chunks()
    finally:
        cancelled.set()
        if not completed:
            cancel_event.set()
        with anyio.CancelScope(shield=True):
            await asyncio.shield(worker)
