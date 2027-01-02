"""Model loading, request batching, and inference configuration."""

import asyncio
import gc
import json
import os
import time
from dataclasses import dataclass
from functools import partial
from threading import Event

import torch
from fastapi import HTTPException
import yaml

from eole.predict.engine import InferenceEnginePY
from eole.config.run import PredictConfig
from eole.utils.logging import logger
from eole.server.utils import estimate_tokens
from eole.data.chat_template import render_chat_template
from eole.server.ui_speculation import capabilities
from eole.server.traffic import Traffic


def is_audio_model(model):
    config = getattr(getattr(model, "engine", None), "config", None)
    settings = getattr(model, "pre_config", {})
    return getattr(config, "data_type", settings.get("data_type")) == "audio"


def require_model(server, model_id):
    """Return the loaded model for *model_id*, or the 404 every route answers with."""
    model = server.models.get(model_id)
    if model is None:
        raise HTTPException(404, "Unknown model")
    return model


class Server(object):
    """
    Main server class to manage configuration, models and corresponding constraints.
    """

    def __init__(self):
        self.start_time = time.time()
        self.traffic = Traffic()
        self.models = {}
        self.models_root = None
        self.model_policy = None
        self.workspace = {}
        self.knowledge_config = {}
        self.model_lock = asyncio.Lock()
        self.model_activity = None

    def start(self, server_config_path, *, load_preloaded=True):
        """
        Initialize the server with the given configuration.
        """
        with open(server_config_path) as f:
            server_config = yaml.safe_load(f)
        options = server_config.get("serving", {})
        if not isinstance(options, dict):
            raise ValueError("serving must be a mapping")
        self.traffic = Traffic(**options)
        self.models_root = server_config["models_root"]
        self.model_policy = server_config.get("model_policy")
        if self.model_policy not in (None, "single", "keep_loaded"):
            raise ValueError("model_policy must be single or keep_loaded")
        self.workspace = server_config.get("workspace", {})
        self.knowledge_config = server_config.get("knowledge", {})
        if any(m.get("continuous") is not None for m in server_config["models"]):
            if len(server_config["models"]) != 1 or self.model_policy == "single":
                raise ValueError("Continuous serving requires a dedicated single-model server without single policy")
        defaults = self.workspace.get("models", {})
        models = {model["id"]: model for model in server_config["models"]}
        roles = {"chat", "translate", "ocr", "knowledge", "audio"}
        if defaults.keys() - roles or set(defaults.values()) - models.keys():
            raise ValueError(
                "workspace.models must map chat, translate, ocr, knowledge or audio to configured model IDs"
            )
        if "audio" in defaults and models[defaults["audio"]].get("config", {}).get("data_type") != "audio":
            raise ValueError("workspace.models.audio requires a model configured with data_type: audio")
        if self.workspace.get("default_view", "chat") not in ("chat", "translate", "ocr", "knowledge", "subtitles"):
            raise ValueError("workspace.default_view must be chat, translate, ocr, knowledge or subtitles")
        if self.model_policy == "single" and sum(bool(m.get("preload")) for m in server_config["models"]) > 1:
            raise ValueError("single model policy permits at most one preloaded model")
        for model in server_config["models"]:
            # instantiate models
            model_id = model["id"]
            model_path = model["path"]
            self.models[model_id] = Model(
                model_id=model_id,
                model_path=model_path,
                preload=bool(model.get("preload")),
                models_root=self.models_root,
                model_type=model.get("model_type", "default"),
                pre_config=model.get("config", {}),
                translation_config=model.get("translation", {}),
                warmup=model.get("warmup", False),
                dflash2_config=model.get("dflash2", {}),
                continuous_config=model.get("continuous"),
                max_pending=model.get("max_pending", 32),
                revision=model.get("revision"),
                traffic=self.traffic,
            )
            if load_preloaded and self.models[model_id].preload:
                self.models[model_id].load()

    def available_models(self):
        """
        Return a list of available models.
        """
        models = []
        for model_id, model in self.models.items():
            models.append({"id": model_id})
        return models

    def readiness(self):
        """Describe request readiness without loading or warming a model."""
        models = []
        ready = bool(self.models) and not self.traffic.draining
        # Servers that switch between models may evict a startup preload.
        keep_preloaded = self.model_policy == "keep_loaded" or len(self.models) == 1
        for model_id, model in self.models.items():
            required = keep_preloaded and model.preload
            engine = model.engine
            available = model.loaded and engine is not None and not model.unloading
            continuous = getattr(engine, "continuous", None)
            if continuous is not None:
                available = available and continuous.error is None and not continuous.stopping.is_set()
            if available:
                status = "ready"
            elif required or model.loaded:
                status = "unavailable"
            else:
                status = "on_demand"
            models.append({"id": model_id, "status": status, "required": required})
            ready = ready and (available or not required)
        return ready, models

    async def unload_model(self, model_id):
        model = self.models[model_id]
        if not model.loaded or model.unloading:
            return
        model.unloading = True

        async def shutdown():
            try:
                task = model.processing_task
                if task is not None and not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                model.processing_task = None
                model.reject_pending()
                await asyncio.to_thread(model.unload)
            finally:
                model.unloading = False

        cleanup = asyncio.create_task(shutdown())
        try:
            await asyncio.shield(cleanup)
        finally:
            if not cleanup.done():
                await asyncio.shield(cleanup)

    async def maybe_load_model(self, model_id_to_load, *, audio=False):
        """Check the requested input type before switching API models."""
        model = require_model(self, model_id_to_load)
        if is_audio_model(model) != audio:
            detail = "Select an audio model" if audio else "Text inference is not available for audio models"
            raise HTTPException(422, detail)
        if self.model_policy != "keep_loaded":
            await self._unload_others(model_id_to_load)
        await model.ensure_loaded()

    async def _unload_others(self, model_id_to_load):
        try:
            for model_id, model in self.models.items():
                if model_id != model_id_to_load and model.loaded:
                    self.model_activity = dict(model=model_id, message=f"Unloading {model_id}…")
                    await self.unload_model(model_id)
        finally:
            self.model_activity = None

    async def prepare_model(self, model_id, row):
        """Workspace loading; caller owns model_lock for single-model deployments."""
        if self.model_policy == "single":
            await self._unload_others(model_id)
        model = self.models[model_id]
        if not model.loaded:
            row["status"] = "loading"
            self.model_activity = dict(model=model_id, message=f"Loading {model_id}…")
            try:
                await model.ensure_loaded()
            finally:
                self.model_activity = None
        row["status"] = "preparing"


@dataclass
class QueuedRequest:
    inputs: any
    settings: dict
    is_chat: bool
    future: asyncio.Future
    timestamp: float
    expiry: asyncio.TimerHandle | None = None


class Model(object):
    """
    Represents a single model in the server.
    """

    def __init__(
        self,
        model_id=None,
        model_path=None,
        preload=False,
        models_root=None,
        model_type=False,
        pre_config={},
        translation_config=None,
        warmup=False,
        dflash2_config=None,
        continuous_config=None,
        max_pending=32,
        revision=None,
        traffic=None,
    ):
        self.traffic = traffic or Traffic()
        self.unloading = False
        self.load_lock = asyncio.Lock()
        from eole.models.hf_resolver import is_hf_model_id, validate_revision

        self.revision = validate_revision(revision)
        if revision and not is_hf_model_id(os.path.expandvars(model_path)):
            raise ValueError("revision requires a Hugging Face model ID")
        self.continuous_config = continuous_config
        if continuous_config is not None:
            if not isinstance(continuous_config, dict) or set(continuous_config) - {
                "slots",
                "max_pending",
                "prefill_chunk_size",
                "prefill_idle_chunk_size",
                "prefix_cache_entries",
                "kv_cache_dtype",
                "kv_cache_scales",
                "compiled",
            }:
                raise ValueError("Invalid continuous serving options")
        self.loaded = False
        self.engine = None
        self.model_id = model_id
        self.preload = preload
        self.models_root = models_root
        self.model_path = model_path
        self.local_path = None
        self.model_type = model_type
        self.pre_config = pre_config
        self.translation_config = translation_config or {}
        self.warmup_on_load = warmup
        dflash2_config = dflash2_config or {}
        if set(dflash2_config) - {"path", "quantization"}:
            raise ValueError("dflash2 accepts path and quantization only")
        path = dflash2_config.get("path", pre_config.get("dflash2_model"))
        precision = dflash2_config.get("quantization", pre_config.get("dflash2_quantization", "int8"))
        if precision not in ("none", "int8") or (path is not None and not isinstance(path, str)):
            raise ValueError("dflash2 requires a local path and none/int8 projection quantization")
        self.speculation_defaults = dict(
            mode=(
                "dflash2"
                if pre_config.get("dflash2_model")
                else "mtp" if pre_config.get("self_speculative_decoding") else "off"
            ),
            mtp=bool(pre_config.get("self_speculative_decoding")),
            path=os.path.expanduser(os.path.expandvars(path)) if path else None,
            quantization=precision,
        )
        # Select once, before preload/warmup, so readiness covers the same
        # engine that the workspace will use for its first default request.
        # Do not reapply this on load(): explicit UI switches must stay intact.
        if dflash2_config and capabilities(self)["dflash2_available"]:
            self.pre_config = {
                **pre_config,
                "dflash2_model": self.speculation_defaults["path"],
                "dflash2_quantization": precision,
                "self_speculative_decoding": True,
            }
            self.speculation_defaults["mode"] = "dflash2"
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError("max_pending must be a positive integer")
        self.request_queue = asyncio.Queue(maxsize=max_pending)
        self.batch_size = pre_config.get("batch_size", 8)
        self.batch_timeout = pre_config.get("batch_timeout", 0.1)
        self.processing_task = None

    def get_config(self):
        self.config = self.build_config(self.local_path)

    def build_config(self, model_path):
        """Apply server defaults and checkpoint metadata without loading weights."""
        return PredictConfig(
            src="dummy",
            model_path=model_path,
            # TODO improve this
            gpu_ranks=[0],
            world_size=1,
            **self.pre_config,
        )

    async def _process_batch(self, batch):
        """Isolate failures and cancellations across incompatible groups."""
        groups = {}
        for req in batch:
            if req.future.done():
                continue
            try:
                key = (json.dumps(req.settings, sort_keys=True), req.is_chat)
            except (TypeError, ValueError) as exc:
                req.future.set_exception(exc)
                continue
            groups.setdefault(key, []).append(req)

        for (_, is_chat), group in groups.items():
            inputs = []
            boundaries = []
            for req in group:
                # Earlier groups may have run while this request expired.
                if req.future.done():
                    continue
                start = len(inputs)
                try:
                    if is_chat:
                        inputs.append(self.apply_chat_template(req.inputs))
                    elif isinstance(req.inputs, list):
                        inputs.extend(req.inputs)
                    else:
                        inputs.append(req.inputs)
                except Exception as exc:
                    req.future.set_exception(exc)
                    continue
                if req.expiry:
                    req.expiry.cancel()
                self.traffic.queue_wait.observe(time.monotonic() - req.timestamp)
                boundaries.append((req, start, len(inputs)))
            if not boundaries:
                continue
            try:
                engine = self.engine
                scores, _, preds = await asyncio.get_running_loop().run_in_executor(
                    engine._thread_pool, partial(engine.infer_list, inputs, settings=group[0].settings)
                )
                for req, start, end in boundaries:
                    if not req.future.done():
                        req.future.set_result((scores[start:end], preds[start:end]))
            except Exception as exc:
                logger.error("Error processing batch: %s", exc)
                for req, _, _ in boundaries:
                    if not req.future.done():
                        req.future.set_exception(exc)

    @staticmethod
    def _reject(req):
        if not req.future.done():
            req.future.set_exception(HTTPException(503, "Model unloading"))

    def reject_pending(self):
        while not self.request_queue.empty():
            self._reject(self.request_queue.get_nowait())
            self.request_queue.task_done()

    async def batch_processor(self):
        while True:
            batch = []
            try:
                first = await self.request_queue.get()
                self.request_queue.task_done()
                if first.future.done():
                    continue
                batch.append(first)
                deadline = asyncio.get_running_loop().time() + self.batch_timeout
                while len(batch) < self.batch_size and asyncio.get_running_loop().time() < deadline:
                    try:
                        async with asyncio.timeout_at(deadline):
                            req = await self.request_queue.get()
                            self.request_queue.task_done()
                        if not req.future.done():
                            batch.append(req)
                    except TimeoutError:
                        break
                await self._process_batch(batch)
            except asyncio.CancelledError:
                for req in batch:
                    self._reject(req)
                raise

    def maybe_retrieve_model(self):
        """
        Download the model if it's not available locally.
        """
        from eole.models.hf_resolver import is_hf_model_id, resolve_preconverted_eole_hf_repo

        path = os.path.expandvars(self.model_path)
        if not is_hf_model_id(path):
            self.local_path = path
            return
        self.local_path = resolve_preconverted_eole_hf_repo(
            path,
            token=self.pre_config.get("hf_token"),
            revision=self.revision,
            cache_dir=os.path.join(os.path.expandvars(self.models_root), path),
        )
        if self.local_path is None:
            raise ValueError(f"Could not resolve pre-converted Eole model {path}. Check the model ID and Hub access.")

    async def ensure_batch_processor(self):
        """
        Start batch processor if not already running.
        Must be called from async context.
        """
        if self.processing_task is None or self.processing_task.done():
            self.processing_task = asyncio.create_task(self.batch_processor())
            logger.info(f"Started batch processor for model {self.model_id}")

    def load(self):
        """
        Create the inference engine.
        """
        self.maybe_retrieve_model()
        self.get_config()
        self.engine = InferenceEnginePY(self.config)
        try:
            if self.continuous_config is not None:
                self.engine.start_continuous(**self.continuous_config)
            elif self.warmup_on_load:
                self.warmup()
        except Exception:
            self.engine.terminate()
            self.engine = None
            raise
        self.loaded = True
        logger.info(f"Loaded model {self.model_id} from: {self.model_path}")

    def warmup(self):
        """Prepare a causal chat model in its inference worker before readiness.

        Draining a short real request warms prefill/drafting as well as the
        verifier. The cancellation token enables request-setting restoration;
        it is never set here. Model loading must finish before exposing health.
        """
        if self.config.world_size > 1 or self.config.beam_size != 1:
            raise ValueError("Server warmup currently requires a single-process, beam_size=1 chat model")
        logger.info("Preparing %s before accepting requests…", self.model_id)
        prompt = self.apply_chat_template(
            [{"role": "user", "content": "Write a detailed paragraph describing a peaceful garden."}]
        )
        source = {"text": prompt, "images": {}} if self.config.data_type == "image" else prompt
        settings = {"max_length": max(32, self.config.self_speculative_num_tokens + 2), "max_length_ratio": 0}
        for _ in self.engine.infer_list_stream(source, settings=settings, cancel_event=Event()):
            pass
        logger.info("%s preparation complete; ready for requests.", self.model_id)

    def unload(self):
        """
        Not super clean, we might want to do better some day...
        """
        # Cancel batch processor if running
        if self.processing_task is not None and not self.processing_task.done():
            self.processing_task.cancel()
            self.processing_task = None

        self.reject_pending()
        if self.engine is not None:
            self.engine.terminate()
        self.loaded = False
        self.engine = None
        gc.collect()
        torch.cuda.empty_cache()
        logger.info(f"Unloaded model {self.model_id}")

    def get_model_limits(self):
        """
        Return ``(max_tokens, max_input_tokens)`` for this model.

        *max_tokens* is the maximum number of generation tokens (``max_length``
        from the inference config).

        *max_input_tokens* is the maximum number of tokens that fit in the
        context window before generation.  It is derived from the effective
        context length:

        1. If ``context_length`` is set explicitly in the inference config, use
           that value.
        2. Otherwise fall back to ``original_max_position_embeddings`` from the
           model's RoPE configuration.
        3. If neither is available, default to 0 (unknown).

        Returns:
            tuple[int, int]: ``(max_tokens, max_input_tokens)``
        """
        if not self.loaded or self.engine is None:
            return 0, 0
        predictor = getattr(self.engine, "predictor", None)
        max_tokens = int(getattr(self.config, "max_length", 0) or 0)
        context_length = int(getattr(self.config, "context_length", 0) or 0)
        if context_length <= 0:
            # Fall back to original_max_position_embeddings from rope config
            rope = getattr(getattr(predictor, "model", None), "decoder", None)
            rope = getattr(rope, "rope", None)
            rope_cfg = getattr(getattr(rope, "model_config", None), "rope_config", None)
            context_length = int(getattr(rope_cfg, "original_max_position_embeddings", 0) or 0)
        max_input_tokens = max(0, context_length - max_tokens)
        return max_tokens, max_input_tokens

    def count_tokens(self, text: str, *, is_chat_prompt: bool = False) -> int:
        """
        Count the number of tokens in *text* using the model's tokenizer.

        The method walks the engine's transform pipeline to find its HF ID
        tokenizer or ``TokenizerTransform`` and tokenizes the string.  If no
        tokenizer is found (e.g. the model uses whitespace splitting), it falls
        back to ``estimate_tokens`` (≈4 chars per token).

        Args:
            text (str): The text to tokenize.
            is_chat_prompt: Apply conversation formatting to rendered SFT prompts.

        Returns:
            int: Token count.
        """
        from eole.transforms.sft import SFTTokenizer
        from eole.transforms.tokenize import TokenizerTransform
        from eole.transforms.tokenize_id import HuggingfaceTokenizer

        if not self.loaded or self.engine is None:
            return estimate_tokens(text)
        transform_pipe = getattr(self.engine, "transform_pipe", None)
        if transform_pipe is not None:
            for transform in getattr(transform_pipe, "transforms", []):
                if is_chat_prompt and isinstance(transform, SFTTokenizer):
                    return len(transform.apply({"src": text, "cid": "infer"})["src_ids"])
                if isinstance(transform, HuggingfaceTokenizer):
                    return len(transform.tokenize_string(text, side="src")[0])
                if isinstance(transform, TokenizerTransform):
                    try:
                        return len(transform._tokenize(text, side="src"))
                    except Exception:
                        break
        return estimate_tokens(text)

    def apply_chat_template(self, inputs, tools=None, tool_choice=None, enable_thinking=False, reasoning_effort=None):
        return render_chat_template(
            inputs,
            config=self.config,
            chat_template=self.config.chat_template,
            model_path=self.local_path,
            model_id=self.model_id,
            tools=tools,
            tool_choice=tool_choice,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )

    async def ensure_loaded(self):
        if self.unloading:
            raise HTTPException(503, "Model unloading")
        if not self.loaded:
            async with self.load_lock:
                if not self.loaded:
                    task = asyncio.create_task(asyncio.to_thread(self.load))
                    try:
                        await asyncio.shield(task)
                    finally:
                        if not task.done():
                            await asyncio.shield(task)

    async def infer_async(self, inputs, settings=None, is_chat=False):
        """
        Queue inference request and wait for result.
        """
        await self.ensure_loaded()

        if getattr(self.engine, "continuous", None) is not None:
            raise ValueError("Continuous mode reserves this engine for scheduler streaming")

        # Ensure batch processor is running (async operation)
        await self.ensure_batch_processor()

        future = asyncio.Future()
        req = QueuedRequest(
            inputs=inputs, settings=dict(settings or {}), is_chat=is_chat, future=future, timestamp=time.monotonic()
        )
        # A cancelled waiter can remain behind a long-running batch. Reclaim
        # its slot on saturation without changing the order of live requests.
        if self.request_queue.full():
            for _ in range(self.request_queue.qsize()):
                pending = self.request_queue.get_nowait()
                self.request_queue.task_done()
                if not pending.future.done():
                    self.request_queue.put_nowait(pending)
        try:
            self.request_queue.put_nowait(req)
        except asyncio.QueueFull:
            raise HTTPException(429, "Model request queue is full. Retry later.") from None

        def expire():
            if not future.done():
                future.set_exception(HTTPException(504, "Batch queue deadline exceeded"))

        timeout = self.traffic.options.queue_timeout
        if timeout is not None:
            req.expiry = asyncio.get_running_loop().call_later(timeout, expire)
        try:
            return await future
        finally:
            if req.expiry:
                req.expiry.cancel()
