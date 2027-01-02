"""Bundled local workspace and request-scoped inference telemetry."""

import asyncio
from pathlib import Path
import threading
from typing import Literal
from time import perf_counter

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

import eole
from eole.predict.streamer import GenerationCancelled
from eole.server import audio
from eole.server.ui_subtitles import register_subtitles, speech_defaults
from eole.server.subtitle_jobs import register_jobs
from eole.server.model import is_audio_model, require_model
from eole.server.ui_images import ChatImage, chat_prompt, image_capabilities
from eole.server.ui_runtime import Workspace, event
from eole.server.ui_speculation import capabilities, selection
from eole.server.ui_knowledge import register_knowledge
from eole.server.ui_ocr import register_ocr
from eole.server.ui_ocr_models import ocr_adapter
from eole.server.ui_documents import register_document_import
from eole.server.ui_translation import register_translation, translation_capabilities
from eole.predict.generator import GeneratorLM


class UIMessage(BaseModel):
    role: str = Field(pattern="^(system|user|assistant)$")
    content: str = Field(max_length=500000)
    images: list[ChatImage] = Field(default_factory=list, max_length=4)
    reasoning_content: str | None = Field(default=None, max_length=500000)


class UIChat(BaseModel):
    model: str
    messages: list[UIMessage] = Field(min_length=1, max_length=200)
    max_tokens: int = Field(default=16384, ge=1, le=32768)
    preset: str = Field(default="fast", pattern="^(fast|creative)$")
    vocabulary_quantization: Literal["none", "int8", "int4"] | None = None
    speculation: Literal["off", "mtp", "dflash2"] | None = None
    dflash2_quantization: Literal["none", "int8"] | None = None
    thinking: bool = False
    temperature: float = Field(default=0.7, ge=0, le=2)

    @model_validator(mode="after")
    def validate_images(self):
        if sum(len(message.images) for message in self.messages) > 4:
            raise ValueError("At most four images are supported per conversation request")
        if any(message.images and message.role != "user" for message in self.messages):
            raise ValueError("Images can only be attached to user messages")
        return self


class Hardware:
    """Optional host telemetry, cached away from the token loop."""

    def __init__(self):
        self.cached = {}
        self.updated = 0
        self.lock = threading.Lock()

    def read(self):
        with self.lock:
            if perf_counter() - self.updated < 2:
                return self.cached
            out = {"gpus": [], "cpu_percent": None, "ram_used_gib": None, "ram_total_gib": None}
            try:
                import psutil

                memory = psutil.virtual_memory()
                out.update(
                    cpu_percent=psutil.cpu_percent(),
                    ram_used_gib=memory.used / 2**30,
                    ram_total_gib=memory.total / 2**30,
                )
            except (ImportError, OSError):
                pass
            try:
                import pynvml

                pynvml.nvmlInit()
                try:
                    for index in range(pynvml.nvmlDeviceGetCount()):
                        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                        name = pynvml.nvmlDeviceGetName(handle)
                        gpu = {
                            "index": index,
                            "name": name.decode() if isinstance(name, bytes) else name,
                            "used_gib": memory.used / 2**30,
                            "total_gib": memory.total / 2**30,
                        }
                        for field, getter in (
                            ("utilization", lambda: pynvml.nvmlDeviceGetUtilizationRates(handle).gpu),
                            ("temperature", lambda: pynvml.nvmlDeviceGetTemperature(handle, 0)),
                            ("power_w", lambda: pynvml.nvmlDeviceGetPowerUsage(handle) / 1000),
                        ):
                            try:
                                gpu[field] = getter()
                            except pynvml.NVMLError:
                                gpu[field] = None
                        out["gpus"].append(gpu)
                finally:
                    pynvml.nvmlShutdown()
            except (ImportError, OSError):
                pass
            except Exception:
                # Driver telemetry is optional; inference must remain available.
                pass
            self.cached, self.updated = out, perf_counter()
            return out


async def read_recording(request: Request) -> bytes:
    media = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if not media.startswith("audio/") and media not in ("video/mp4", "video/webm", "application/octet-stream"):
        raise HTTPException(415, "Send one audio recording as the request body.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > audio.MAX_BYTES:
            raise HTTPException(413, "Recording exceeds 8 MiB.")
        data.extend(chunk)
    if not data:
        raise HTTPException(422, "The recording is empty.")
    return bytes(data)


class UIRoutes:
    """The bundled workspace: home page, state, cancellation, dictation and chat."""

    def __init__(self, server, workspace, assets):
        self.server = server
        self.workspace = workspace
        self.assets = assets
        # Aliases the handlers read: one workspace, one view of its state.
        self.recent = workspace.recent
        self.active = workspace.active
        self.lock = workspace.lock
        self.hardware = Hardware()

    def home(self):
        return FileResponse(self.assets / "index.html")

    async def state(self):
        models = []
        for model_id, model in self.server.models.items():
            config = getattr(model.engine, "config", None) if model.loaded else None
            settings = model.pre_config
            ocr = ocr_adapter(model)
            is_audio = is_audio_model(model)
            accepts_text = ocr is None and not is_audio
            translation = translation_capabilities(model)
            chat = accepts_text and not translation["preferred"] and translation["prompt_style"] != "raw"
            speculation = capabilities(model)
            models.append(
                {
                    "id": model_id,
                    "loaded": model.loaded,
                    "audio": is_audio,
                    **({"speech": speech_defaults(model)} if is_audio else {}),
                    "translation": {**translation, "available": accepts_text and translation["available"]},
                    "chat_available": chat,
                    "images_supported": image_capabilities(model),
                    "ocr": ocr is not None,
                    "ocr_layout": bool(ocr and ocr.layout),
                    "dtype": str(getattr(config, "compute_dtype", settings.get("compute_dtype", "auto"))),
                    "quant_type": getattr(config, "quant_type", ""),
                    "weight_bits": (
                        getattr(config, "w_bit", None)
                        if getattr(config, "quant_type", "") not in ("", "gguf")
                        else None
                    ),
                    "vocabulary_quantization": getattr(
                        config, "vocabulary_quantization", settings.get("vocabulary_quantization", "none")
                    ),
                    "context_length": getattr(config, "context_length", settings.get("context_length")),
                    "max_tokens": getattr(config, "max_length", settings.get("max_length", 16384)),
                    "mtp_configured": speculation["mtp_available"],
                    "mtp_draft_tokens": getattr(
                        config, "self_speculative_num_tokens", settings.get("self_speculative_num_tokens", 0)
                    ),
                    "fuse_kvq": getattr(config, "fuse_kvq", settings.get("fuse_kvq", False)),
                    "fuse_gate": getattr(config, "fuse_gate", settings.get("fuse_gate", False)),
                    "speculation": speculation,
                    "streaming_supported": not is_audio
                    and getattr(config, "world_size", settings.get("world_size", 1)) == 1
                    and (not model.loaded or isinstance(model.engine.predictor, GeneratorLM)),
                }
            )
        return {
            "workspace": getattr(self.server, "workspace", {}),
            "model_policy": getattr(self.server, "model_policy", "keep_loaded"),
            "model_activity": getattr(self.server, "model_activity", None),
            "version": eole.__version__,
            "compile_enabled": eole.EOLE_TORCH_COMPILE,
            "compile_mode": eole.EOLE_COMPILE_MODE,
            "models": models,
            "hardware": await asyncio.to_thread(self.hardware.read),
            "active": [{k: v for k, v in row.items() if k != "cancel"} for row in self.active.values()],
            "recent": list(self.recent),
        }

    async def cancel(self, request_id: str):
        row = self.active.get(request_id)
        if row is None:
            raise HTTPException(404, "Request is no longer running")
        row["cancel"].set()
        row["status"] = "stopping"
        return {"status": "stopping"}

    async def transcribe(self, request: Request) -> dict[str, str]:
        """Post one raw audio recording (up to 8 MiB, 120 seconds) to the workspace audio model.

        Send encoded bytes, not a file path or a multipart form. Returns `{"text": "..."}`.
        """
        model_id = getattr(self.server, "workspace", {}).get("models", {}).get("audio")
        if model_id is None:
            raise HTTPException(404, "Dictation is not configured for this workspace.")
        recording = await read_recording(request)
        try:
            return {"text": await self._dictate(model_id, recording)}
        except GenerationCancelled as exc:
            raise HTTPException(499, "Dictation cancelled.") from exc
        except audio.InvalidAudio as exc:
            raise HTTPException(422, str(exc)) from exc
        except ImportError as exc:
            raise HTTPException(503, str(exc)) from exc

    async def _dictate(self, model_id, recording):
        model = require_model(self.server, model_id)
        if not is_audio_model(model):
            raise audio.InvalidAudio("Dictation requires an audio model.")
        started = perf_counter()
        async with self.workspace.track(model_id, "dictation") as row, self.lock:
            cancel = row["cancel"]

            async def prepare():
                await self.workspace.prepare(model_id, model, row)
                row["status"] = "transcribing"

            try:
                row["status"] = "preparing"
                text = await audio.transcribe(model, recording, prepare=prepare, cancel_event=cancel)
            except Exception:
                row["status"] = "cancelled" if cancel.is_set() else "error"
                raise
            row.update(status="complete", request_seconds=perf_counter() - started)
            return text

    async def chat(self, request: UIChat):
        model = require_model(self.server, request.model)
        if is_audio_model(model):
            raise HTTPException(422, "Select a chat model for this conversation.")

        async def events():
            started = perf_counter()
            async with self.workspace.track(request.model, "chat") as row:
                cancel_event = row["cancel"]
                yield event("start", request_id=row["id"])
                try:
                    async with self.lock:
                        if cancel_event.is_set():
                            row["status"] = "cancelled"
                            yield event("done", stats={"cancelled": True, "output_tokens": 0})
                            return
                        row["status"] = "preparing"
                        mode = selection(
                            model,
                            request.speculation,
                            eligible=request.preset == "fast" and not any(m.images for m in request.messages),
                        )
                        await self.workspace.prepare(
                            request.model,
                            model,
                            row,
                            vocabulary_quantization=request.vocabulary_quantization,
                            speculation=mode,
                            dflash2_quantization=request.dflash2_quantization,
                        )
                        if not isinstance(model.engine.predictor, GeneratorLM):
                            raise ValueError("Chat requires a decoder-only model; use Translate for translation models")
                        prompt, budget_text = await asyncio.to_thread(
                            chat_prompt, model, request.messages, request.thinking
                        )
                        settings = {
                            "max_length": request.max_tokens,
                            "beam_size": 1,
                            "n_best": 1,
                            "batch_size": 1,
                            "min_length": 0,
                            "report_time": True,
                            "top_k": 1 if request.preset == "fast" else 40,
                            "temperature": 1.0 if request.preset == "fast" else request.temperature,
                            "top_p": 0.0 if request.preset == "fast" else 0.95,
                            "self_speculative_decoding": mode != "off",
                        }
                        submission = perf_counter()
                        async for item in self.workspace.generate(
                            model, prompt, settings, cancel_event, row, budget_text=budget_text
                        ):
                            if item["type"] == "stats":
                                stats = item["stats"]
                            else:
                                yield event("delta", kind=item["kind"], text=item["text"])
                        if stats.get("first_token_seconds") is not None:
                            stats["first_token_seconds"] += submission - started
                        stats["request_seconds"] = perf_counter() - started
                        row.update(stats)
                        row["status"] = "cancelled" if stats.get("cancelled") else "complete"
                        yield event("done", stats=stats)
                except Exception as exc:
                    row["status"] = "error"
                    yield event("error", message=str(exc))

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )


def register_ui(app, server):
    assets = Path(__file__).with_name("web")
    app.mount("/ui/assets", StaticFiles(directory=assets), name="ui-assets")
    workspace = Workspace(server)
    register_translation(app, server, workspace)
    register_subtitles(app, server, workspace)
    register_jobs(app, server, workspace)
    register_document_import(app)
    register_ocr(app, server, workspace)
    register_knowledge(app, server, workspace)
    routes = UIRoutes(server, workspace, assets)
    app.get("/", include_in_schema=False)(routes.home)
    app.get("/ui/state")(routes.state)
    app.post("/ui/cancel/{request_id}")(routes.cancel)
    app.post("/ui/chat")(routes.chat)
    binary = {"schema": {"type": "string", "format": "binary"}}
    body = {"required": True, "content": {"application/octet-stream": binary, "audio/*": binary}}
    app.post("/ui/transcribe", openapi_extra={"requestBody": body})(routes.transcribe)
