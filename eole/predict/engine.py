"""Shared inference entry points and native PyTorch execution."""

import os
from typing import List, Tuple, Optional, Dict, Any
from time import time
import torch

from eole import EOLE_TORCH_COMPILE, EOLE_COMPILE_MODE
from eole.constants import CorpusTask, InferenceConstants
from eole.data.audio.utils import load_audio
from eole.data.batching import build_dynamic_dataset_iter
from eole.utils.logging import init_logger
from eole.utils.device import configure_cuda_backends
from eole.transforms import get_transforms_cls, make_transforms, TransformPipe
from eole.predict import build_predictor
from eole.predict.alignment import SpeechAligner
from eole.predict.inference import request_settings


class InferenceEngine:
    """Wrapper Class to run Inference.

    Args:
        config: inference options
    """

    def __init__(self, config):
        self.config = config
        self.model_type = None
        configure_cuda_backends()

    def predict_batch(self, batch):
        """Predict a single batch. To be implemented by subclasses."""
        raise NotImplementedError

    def _predict(self, infer_iter, settings: Optional[Dict[str, Any]] = None):
        """Internal prediction method. To be implemented by subclasses."""
        raise NotImplementedError

    def _flatten_results(
        self, scores: List[List[float]], estims: Optional[List[List[float]]], preds: List[List[str]]
    ) -> Tuple[List[float], List[float], List[str]]:
        """Flatten nested prediction results."""
        flatten_preds = [text for sublist in preds for text in sublist]
        flatten_scores = [score for sublist in scores for score in sublist]

        if estims is not None:
            flatten_estims = [estim for sublist in estims for estim in sublist]
        else:
            flatten_estims = [InferenceConstants.DEFAULT_ESTIM_VALUE] * len(flatten_scores)

        return flatten_scores, flatten_estims, flatten_preds

    def _write_predictions_to_file(self, scores: List[float], estims: List[float], preds: List[str], output_path: str):
        """Write predictions to output file with optional scores."""
        import codecs

        with codecs.open(output_path, "w+", "utf-8") as out_file:
            if self.config.with_score:
                if len(scores) > 0:
                    lines = [
                        f"{pred}{InferenceConstants.OUTPUT_DELIMITER}{score}"
                        f"{InferenceConstants.OUTPUT_DELIMITER}{estim}"
                        for pred, score, estim in zip(preds, scores, estims)
                    ]
                else:
                    lines = [str(estim) for estim in estims]
                out_file.write("\n".join(lines) + "\n")
            else:
                out_file.write("\n".join(preds) + "\n")

    def infer_file(self) -> Tuple[List[List[float]], Optional[List[List[float]]], List[List[str]]]:
        """File inference. Source file must be the config.src argument."""
        if self.config.world_size <= 1:
            infer_iter = self._build_inference_iterator()
            scores, estims, preds = self._predict(infer_iter)
        else:
            scores, estims, preds = self.infer_file_parallel()

        if getattr(self.config, "reranking", None) is not None:
            from eole.predict.rerank import rerank_file

            scores, estims, preds = rerank_file(self.config, scores, estims, preds)
        flatten_scores, flatten_estims, flatten_preds = self._flatten_results(scores, estims, preds)
        self._write_predictions_to_file(flatten_scores, flatten_estims, flatten_preds, self.config.output)

        return scores, estims, preds

    def _build_inference_iterator(
        self, src: Optional[List[str | bytes | torch.Tensor]] = None, tgt: Optional[str] = None
    ):
        """Build dynamic dataset iterator for inference."""
        return build_dynamic_dataset_iter(
            self.config,
            self.transforms,
            self.vocabs,
            task=CorpusTask.INFER,
            src=src,
            tgt=tgt,
            device_id=self.device_id,
            model_type=self.model_type,
        )

    def infer_list(
        self, src: List[str | bytes | torch.Tensor], settings: Optional[Dict[str, Any]] = None
    ) -> Tuple[List[List[float]], Optional[List[List[float]]], List[List[str]]]:
        """Infer from strings, or for audio, paths, encoded bytes or mono waveforms at the model sample rate."""
        settings = settings or {}

        if self.config.world_size <= 1:
            infer_iter = self._build_inference_iterator(src=src)
            scores, estims, preds = self._predict(infer_iter, settings=settings)
        else:
            scores, estims, preds = self.infer_list_parallel(src, settings=settings)

        return scores, estims, preds

    def infer_list_stream(self, src: str, settings: Optional[Dict[str, Any]] = None):
        """Stream inference results for a single input string.

        This is a generator that yields decoded text chunks as they are
        produced by the model, enabling a chatbot-style streaming interface
        instead of waiting for the full response.

        Only supported for decoder-only (LM) models (``GeneratorLM``).
        Streaming with encoder-decoder or encoder-only models falls back to
        returning the complete prediction as a single chunk at the end.

        Args:
            src (str): Single input string to run inference on.
            settings (dict, optional): Override inference settings
                (e.g. ``temperature``, ``max_length``).

        Yields:
            str: Decoded text chunks, one per generated token (or
            slightly larger chunks when the detokenizer defers output
            to avoid partial multi-byte / subword-piece artefacts).

        Raises:
            NotImplementedError: If world_size > 1 (parallel mode).

        Example::

            engine = InferenceEnginePY(config)
            for chunk in engine.infer_list_stream("Tell me a joke"):
                print(chunk, end="", flush=True)
        """
        raise NotImplementedError

    def infer_file_parallel(self, settings: Optional[Dict[str, Any]] = None):
        """File inference in multiprocessing with partitioned models."""
        raise NotImplementedError("The inference in multiprocessing with partitioned models is not implemented.")

    def infer_list_parallel(self, src: List[str], settings: Optional[Dict[str, Any]] = None):
        """List inference in multiprocessing with partitioned models."""
        raise NotImplementedError("The inference in multiprocessing with partitioned models is not implemented.")

    def _score(self, infer_iter, settings: Optional[Dict[str, Any]] = None):
        """Internal scoring method. To be implemented by subclasses."""
        raise NotImplementedError

    def score_file(self, settings: Optional[Dict[str, Any]] = None):
        """File scoring. Source file must be the config.src argument."""
        if self.config.world_size <= 1:
            infer_iter = self._build_inference_iterator(tgt=self.config.src)
            score_results = self._score(infer_iter, settings=settings)
        else:
            score_results = self.score_file_parallel(settings=settings)

        return score_results

    def score_list(self, src: List[str], settings: Optional[Dict[str, Any]] = None):
        """List of strings scoring."""
        if self.config.world_size <= 1:
            infer_iter = self._build_inference_iterator(src=src, tgt=src)
            score_results = self._score(infer_iter, settings=settings)
        else:
            score_results = self.score_list_parallel(src, settings=settings)

        return score_results

    def score_file_parallel(self, settings: Optional[Dict[str, Any]] = None):
        """File scoring in parallel. To be implemented by subclasses."""
        raise NotImplementedError

    def score_list_parallel(self, src: List[str], settings: Optional[Dict[str, Any]] = None):
        """List scoring in parallel. To be implemented by subclasses."""
        raise NotImplementedError

    def terminate(self):
        """Terminate the inference engine and cleanup resources."""
        pass


class InferenceEnginePY(InferenceEngine):
    """Inference engine subclass to run inference with `predict.py`.

    Args:
        config: inference options
    """

    def __init__(self, config):
        self.continuous = None
        super().__init__(config)
        self.logger = init_logger(config.log_file)
        t0 = time()

        if config.world_size > 1:
            self.logger.info("Init multi-process mode")
            self._initialize_multiprocessing()
        else:
            self.logger.info("Init single process mode")
            self._initialize_single_process()

        self.logger.info("Build and loading model took %.2f sec." % (time() - t0))

    @torch.inference_mode()
    def align_audio(
        self,
        audio: str | os.PathLike | torch.Tensor,
        text: str,
        *,
        language: str | None = None,
        refine_word_timestamps: bool | None = None,
    ) -> dict:
        """Time a supplied transcript with the configured aligner or the model's own reference capability.

        Args:
            audio: File path or mono floating-point waveform at the model's sample rate.
            text: One transcript for the entire recording, in the spoken language.
            language: Language code or 'auto'. Omit to use the configured language.
            refine_word_timestamps: Override boundary refinement. False selects CTC-only timing.

        Returns:
            A dict with the original text, words in absolute seconds, alignment_error and unaligned_words.
        """

        if self.config.world_size > 1 or self.continuous is not None:
            raise ValueError("Reference alignment requires a single-process, non-continuous engine.")
        aligner = getattr(self.predictor, "external_aligner", None) or self.predictor
        if not isinstance(aligner, SpeechAligner):
            raise ValueError("This model does not support reference transcript alignment.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Reference alignment requires a non-empty transcript.")
        if isinstance(audio, (str, os.PathLike)):
            audio = load_audio(os.fspath(audio), sample_rate=aligner.sample_rate)
        if not isinstance(audio, torch.Tensor) or audio.ndim != 1 or not audio.is_floating_point():
            raise ValueError("Expected an audio path or a mono floating-point waveform.")
        return aligner.align_audio(audio, text, language=language, refine_word_timestamps=refine_word_timestamps)

    def start_continuous(self, **options):
        if self.config.world_size > 1 or self.continuous is not None:
            raise ValueError("Continuous serving requires one fresh single-process engine")
        from eole.predict.continuous_service import ContinuousService

        self.continuous = ContinuousService(self, **options)
        self.continuous.start()

    def _initialize_multiprocessing(self):
        """Initialize multiprocessing components for parallel inference."""
        from eole.predict.parallel import ParallelInference

        self._parallel = ParallelInference(self.config)

    def _initialize_single_process(self):
        """Initialize components for single-process inference."""

        if len(self.config.gpu_ranks) > 0:
            self.device_id = self.config.gpu_ranks[0]
        else:
            self.device_id = InferenceConstants.DEFAULT_DEVICE_ID

        # Build predictor and transforms
        self.predictor = build_predictor(self.config, self.device_id, logger=self.logger, report_score=True)

        self.transforms_cls = get_transforms_cls(self.config._all_transform)
        self.vocabs = self.predictor.vocabs
        self.transforms = make_transforms(self.config, self.transforms_cls, self.vocabs)
        self.transform_pipe = TransformPipe.build_from(self.transforms.values())

        # Keep inference and its CUDA graph state on one persistent worker.
        self._thread_pool = self._make_thread_pool()

    def _make_thread_pool(self):
        """Keep inference on one persistent worker; decoder caches are shared.

        Initialize graph-tree TLS for legacy compiled paths after model switches.
        Compilation/warmup stays request-scoped and is included in its timings.
        """
        import concurrent.futures

        from eole.decoders.decoder_graph import initialize_cuda_graph_thread

        initializer = (
            initialize_cuda_graph_thread
            if EOLE_TORCH_COMPILE and EOLE_COMPILE_MODE in ("0", "2") and torch.cuda.is_available()
            else None
        )
        return concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="eole-infer",
            initializer=initializer,
        )

    @torch.inference_mode()
    def _predict(
        self, infer_iter, settings: Optional[Dict[str, Any]] = None, streamer=None
    ) -> Tuple[List[List[float]], Optional[List[List[float]]], List[List[str]]]:
        """Run prediction on inference iterator."""
        if getattr(self, "continuous", None) is not None:
            raise ValueError("This engine is reserved for continuous Responses serving")
        with request_settings(self.predictor, settings):
            return self.predictor._predict(
                infer_iter,
                infer_iter.transforms,
                self.config.attn_debug,
                self.config.align_debug,
                streamer=streamer,
            )

    def _score(self, infer_iter, settings: Optional[Dict[str, Any]] = None):
        """Run scoring on inference iterator."""
        if getattr(self, "continuous", None) is not None:
            raise ValueError("This engine is reserved for continuous Responses serving")
        with request_settings(self.predictor, settings, scoring=True):
            return self.predictor._score(infer_iter)

    def infer_list_stream(
        self,
        src: str,
        settings: Optional[Dict[str, Any]] = None,
        generation_stats: Optional[Dict[str, Any]] = None,
        cancel_event=None,
        preserve_special_tokens=False,
    ):
        """Stream inference results for a single input string.

        Runs inference in a persistent thread-pool worker and yields decoded
        text chunks as they are produced token by token.  This is the
        recommended API for interactive / chatbot-style use cases.

        Only supported for single-process mode (``world_size <= 1``) and
        decoder-only (LM) models. Encoder-decoder models are not supported
        for streaming.

        Args:
            src (str): A single input string.
            settings (dict, optional): Override inference settings such as
                ``temperature``, ``max_length``, ``top_k``, ``top_p``.
            generation_stats (dict, optional): Filled by the inference worker
                with exact emitted-token count, stop reason and request timings.
                When supplied, terminal EOS tokens are omitted from text.
            preserve_special_tokens (bool): Retain HF tokenizer structured output markers.
            cancel_event (threading.Event, optional): Cooperative stop signal;
                cancellation waits for the current forward/warmup to finish.

        Yields:
            str: Decoded text chunks produced by the model.

        Raises:
            NotImplementedError: If called when ``world_size > 1``.

        Example::

            engine = InferenceEnginePY(config)
            for chunk in engine.infer_list_stream("Tell me a joke"):
                print(chunk, end="", flush=True)
            print()
        """
        if getattr(self, "continuous", None) is not None:
            yield from self.continuous.stream(src, settings, generation_stats, cancel_event, preserve_special_tokens)
            return

        from eole.predict.streamer import GenerationStreamer, GenerationCancelled
        from time import perf_counter

        if self.config.world_size > 1:
            raise NotImplementedError("infer_list_stream is not supported in parallel (world_size > 1) mode.")

        settings = settings or {}

        streamer = GenerationStreamer(
            vocabs=self.vocabs,
            transform_pipe=self.transform_pipe,
            id_tokenization=getattr(self.predictor, "id_tokenization", True),
            eos_token_ids=self.predictor._tgt_eos_idx if generation_stats is not None else (),
            cancel_event=cancel_event,
            preserve_special_tokens=preserve_special_tokens,
            timeout=600.0,
        )

        exception_holder = []
        submitted = perf_counter()

        def _run_inference():
            started = perf_counter()
            self.predictor.decode_timings = []
            self.predictor.warmup_time = []
            self.predictor._speculative_drafted_tokens = 0
            try:
                if streamer.cancelled:
                    raise GenerationCancelled()
                infer_iter = self._build_inference_iterator(src=[src])
                self._predict(infer_iter, settings=settings, streamer=streamer)
            except GenerationCancelled:
                streamer.end()
            except Exception as exc:  # noqa: BLE001
                self.logger.exception("Streaming inference failed (%s): %s", type(exc).__name__, exc)
                # Failed prefill/decode skips GeneratorLM's normal cache teardown.
                # Clear persistent states in this same inference worker before
                # another request can reuse the model. Do not retain the failed
                # forward's traceback: its locals can keep GPU tensors alive.
                exc = exc.with_traceback(None)
                try:
                    model = self.predictor.model
                    model.decoder._disable_cache()
                    if hasattr(model, "clear_mtp_cache"):
                        model.clear_mtp_cache()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception as cleanup_exc:
                    self.logger.warning(f"Streaming failure cleanup failed: {cleanup_exc}")
                exception_holder.append(exc)
                streamer.end()
            finally:
                if generation_stats is not None:
                    timings = getattr(self.predictor, "decode_timings", [])
                    seconds = sum(seconds for _, seconds in timings)
                    tokens = sum(tokens for tokens, _ in timings)
                    drafted = getattr(self.predictor, "_speculative_drafted_tokens", 0)
                    generation_stats.update(
                        queue_seconds=started - submitted,
                        output_tokens=streamer.token_count,
                        stream_first_token_time=streamer.first_token_time,
                        stream_last_token_time=streamer.last_token_time,
                        stopped_on_eos=streamer.last_token_id in streamer.eos_token_ids,
                        cancelled=streamer.cancelled,
                        decode_seconds=seconds if timings else None,
                        decode_tokens=tokens if timings else None,
                        decode_tokens_per_second=tokens / seconds if seconds > 0 else None,
                        first_token_seconds=(
                            (streamer.first_token_time - started) if streamer.first_token_time else None
                        ),
                        warmup_seconds=sum(getattr(self.predictor, "warmup_time", [])),
                        speculation_mode=(
                            "dflash2"
                            if drafted and getattr(self.predictor, "dflash2", None) is not None
                            else "mtp" if drafted else "off"
                        ),
                        mtp_active=drafted > 0,
                        mtp_acceptance=(
                            getattr(self.predictor, "_speculative_accepted_tokens", 0) / drafted if drafted else None
                        ),
                    )

        future = self._thread_pool.submit(_run_inference)

        yield from streamer

        future.result()  # propagate unexpected worker exceptions

        if exception_holder:
            raise exception_holder[0]

    def score_list_parallel(self, src: List[str], settings: Optional[Dict[str, Any]] = None):
        return self._parallel.run(InferenceConstants.SCORE_LIST, src, settings)

    def score_file_parallel(self, settings: Optional[Dict[str, Any]] = None):
        return self._parallel.run(InferenceConstants.SCORE_FILE, self.config.src, settings)

    def infer_file_parallel(self, settings: Optional[Dict[str, Any]] = None):
        return self._parallel.run(InferenceConstants.INFER_FILE, self.config.src, settings)

    def infer_list_parallel(self, src: List[str], settings: Optional[Dict[str, Any]] = None):
        return self._parallel.run(InferenceConstants.INFER_LIST, src, settings)

    @property
    def generation_usage(self):
        """Ordered (source tokens, generated tokens excluding EOS, hit limit) for collect_usage calls."""
        worker = self._parallel if self.config.world_size > 1 else self.predictor
        return worker.generation_usage

    @property
    def output_limit_reached(self) -> bool:
        """Whether any input reached its output limit in the last text prediction."""
        if self.config.world_size > 1:
            return self._parallel.output_limit_reached
        return getattr(self.predictor, "output_limit_reached", False)

    def terminate(self, *, release_weights=False):
        """Stop workers and optionally release the local predictor before returning."""
        if getattr(self, "continuous", None) is not None:
            self.continuous.close()
            self.continuous = None
        if hasattr(self, "_thread_pool"):
            self._thread_pool.shutdown(wait=True)

        if self.config.world_size <= 1:
            runtime = getattr(getattr(getattr(self, "predictor", None), "model", None), "_expert_runtime", None)
            if runtime is not None:
                runtime.close()
            if release_weights:
                # Modules can store bound forward methods that form cycles.
                # Drop the predictor before collecting, so another model can load.
                import gc
                from eole.utils.device import clear_gpu_cache

                self.predictor = None
                del runtime
                gc.collect()
                if self.config.gpu_ranks:
                    clear_gpu_cache()
            return

        self._parallel.close()
