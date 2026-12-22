from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch.nn.functional import log_softmax
from torch.nn.utils.rnn import pad_sequence
from itertools import count, groupby, zip_longest
from copy import deepcopy
from time import time
from math import exp
import codecs
from types import MethodType

from eole.transforms import TransformPipe, AVAILABLE_TRANSFORMS
from eole.constants import DefaultTokens
from eole.predict.prediction import PredictionBuilder
from eole.utils.misc import set_random_seed, report_matrix, sequence_mask, get_device
from eole.utils.alignment import build_align_pharaoh


def _decode_gemv_forward(module, x):
    if torch.is_grad_enabled():
        return torch.nn.Linear.forward(module, x)
    from eole.triton.bf16_gemv import linear

    return linear(x, module.weight, module.bias)


def _fuse_residual_and_router(model, config):
    """Fuse the gated-residual injections and the MoE router/shared gate."""
    if not isinstance(model, torch.nn.Module):
        return
    from eole.modules.gated_residual import GatedResidual
    from eole.modules.moe.moe import MoE

    fuse_residual = getattr(config, "fuse_gated_residual", True)
    for module in model.modules():
        if getattr(module, "checkpoint_weight_layout", None) == "compressed_float":
            module.post_init()
        if isinstance(module, GatedResidual):
            if fuse_residual:
                module.fused_decode = True
            module.fuse_inject()
        elif isinstance(module, MoE):
            module._fuse_router_shared_gate()


def _map_ngram_tables(model, config, extended_graph):
    """Pin the ngram tables in host memory so a decode step only gathers rows."""
    if not (extended_graph and getattr(config, "mapped_ngram_host_memory", False) and torch.version.cuda):
        return
    from eole.modules.ngram_embedding import NgramEmbedding
    from eole.utils.logging import logger

    for module in model.decoder.modules():
        if isinstance(module, NgramEmbedding) and module.table_scale.is_cuda:
            try:
                mapped_bytes = module.prepare_mapped_lookup(module.table_scale.device)
                logger.info("Mapped %.2f GiB of pinned host n-gram weights for decode", mapped_bytes / 2**30)
            except (RuntimeError, ValueError) as exc:
                logger.warning("Mapped n-gram host lookup unavailable, using staged rows: %s", exc)


def _prepare_shared_expert_gemv(module):
    """Concatenate a bf16 shared expert into one bank for single-row decode."""
    shared = module.shared_experts
    if (
        shared is not None
        and getattr(shared, "up_proj", None) is not None
        and type(shared.gate_up_proj) is torch.nn.Linear
        and type(shared.up_proj) is torch.nn.Linear
        and type(shared.down_proj) is torch.nn.Linear
        and shared.gate_up_proj.bias is None
        and shared.up_proj.bias is None
        and shared.down_proj.bias is None
        and shared.gate_up_proj.weight.is_cuda
        and shared.gate_up_proj.weight.dtype == torch.bfloat16
    ):
        with torch.no_grad():
            module._shared_gemv = (
                torch.cat([shared.gate_up_proj.weight, shared.up_proj.weight], dim=0).contiguous(),
                shared.down_proj.weight.contiguous(),
            )


def _prepare_weight_only_experts(model, config, extended_graph):
    """Keep the packed NVFP4 experts resident so decode never dequantises them."""
    backend = getattr(config, "nvfp4_expert_backend", "auto")
    if backend != "weight_only" and not (backend == "auto" and extended_graph):
        return
    from eole.modules.moe.moe import MoE
    from eole.modules.moe.nvfp4_weight_only import NVFP4WeightOnlyExperts
    from eole.utils.logging import logger

    count = 0
    for module in model.modules():
        if not (
            isinstance(module, MoE)
            and module.activation_function == "silu"
            and NVFP4WeightOnlyExperts.supports(module.experts)
        ):
            continue
        native_prefill = getattr(config, "nvfp4_prefill_arithmetic", "w4a16") == "w4a4"
        if native_prefill:
            from eole.ops import _CPP_OPS_AVAILABLE

            device = module.experts[0].gate_up_proj.qweight.device
            if (
                torch.version.cuda is None
                or torch.cuda.get_device_capability(device)[0] != 12
                or not _CPP_OPS_AVAILABLE
            ):
                raise ValueError("Grouped W4A4 prefill requires NVIDIA Blackwell and the Eole CUDA extension")
        module._weight_only_experts = NVFP4WeightOnlyExperts(
            module.experts,
            prefill_max_tokens=getattr(config, "nvfp4_prefill_max_tokens", 0),
            prefill_w4a4=native_prefill,
        )
        _prepare_shared_expert_gemv(module)
        count += 1
    if backend == "weight_only" and not count:
        raise ValueError("Weight-only expert decoding requires resident NVFP4 SiLU experts")
    logger.info("Grouped NVFP4 weight-only decode: %d layers", count)


def _check_dense_quantization(config):
    """Validate the dense quantisation request and return the setting."""
    dense_quantization = getattr(config, "dense_quantization", "none")
    if dense_quantization != "none" and getattr(config, "parallel_gpu", 1) > 1:
        raise ValueError("Runtime dense quantization currently requires single-GPU inference")
    if dense_quantization == "w8a8":
        from eole.ops import _DYNAMIC_QUANT_OPS_AVAILABLE

        if not _DYNAMIC_QUANT_OPS_AVAILABLE:
            raise ValueError("W8A8 decoder quantization requires rebuilt Eole CUDA kernels")
    return dense_quantization


def _quantize_vocabulary(model, config):
    """Replace the output head with its quantised form when asked."""
    vocabulary_quantization = getattr(config, "vocabulary_quantization", "none")
    if vocabulary_quantization == "none":
        return
    from eole.modules.quant.vocabulary_quantization import quantize_vocabulary_head

    if getattr(config, "parallel_gpu", 1) > 1:
        raise ValueError("Runtime vocabulary quantization currently requires single-GPU inference")
    model.generator = quantize_vocabulary_head(
        model.generator,
        int(vocabulary_quantization[3:]),
        config.vocabulary_quantization_group_size,
    )


def _fuse_layer_projections(model, config, extended_graph, dense_quantization):
    """Fuse the KVQ/gate projections layer by layer.

    Returns the number of decoder layers that dense quantisation replaced.
    """
    from eole.config.inference import resolve_auto_flag
    from eole.modules.quant.autoround_linear import finalize_deferred_autoround_linear

    fuse_kvq = resolve_auto_flag(getattr(config, "fuse_kvq", None), auto=extended_graph)
    fuse_gate = resolve_auto_flag(getattr(config, "fuse_gate", None), auto=extended_graph)
    single_row = getattr(config, "batch_size", 1) == 1 and getattr(config, "beam_size", 1) == 1
    dense_count = 0

    decoder = getattr(model, "decoder", None)
    if decoder is not None and hasattr(decoder, "transformer_layers"):
        for layer in decoder.transformer_layers:
            if dense_quantization != "none":
                from eole.modules.quant.dense_quantization import quantize_decoder_layer

                dense_count += quantize_decoder_layer(layer)
            linear_attn = getattr(layer, "linear_attn", None)
            if linear_attn is not None and getattr(config, "parallel_gpu", 1) == 1 and single_row:
                linear_attn.prepare_ab_projections()
            if linear_attn is not None and fuse_kvq:
                linear_attn._fuse_QKVZ()
            self_attn = getattr(layer, "self_attn", None)
            if fuse_kvq and self_attn is not None:
                self_attn._fuse_KVQ()
            mlp = getattr(layer, "mlp", None)
            mlp = getattr(mlp, "shared_experts", mlp)
            if fuse_gate and getattr(mlp, "up_proj", None) is not None:
                mlp._fuse_gate()
            # Repack and release temporary fused layouts before the next layer.
            if finalize_deferred_autoround_linear(layer, w8a8=dense_quantization == "w8a8"):
                # Return unused allocator blocks from concatenation/repacking.
                # This is setup only, never part of decoding.
                torch.cuda.empty_cache()

    encoder = getattr(model, "encoder", None)
    if encoder is not None and hasattr(encoder, "transformer_layers"):
        for layer in encoder.transformer_layers:
            self_attn = getattr(layer, "self_attn", None)
            if fuse_kvq and self_attn is not None:
                self_attn._fuse_KVQ()
            mlp = getattr(layer, "mlp", None)
            mlp = getattr(mlp, "shared_experts", mlp)
            if fuse_gate and getattr(mlp, "up_proj", None) is not None:
                mlp._fuse_gate()
            # Repack and release temporary fused layouts before the next layer.
            if finalize_deferred_autoround_linear(layer):
                # Return unused allocator blocks from concatenation/repacking.
                # This is setup only, never part of decoding.
                torch.cuda.empty_cache()
    return dense_count


def _prepare_decode_gemv(model, config, extended_graph):
    """Route the remaining bf16 linears through the single-row GEMV kernel."""
    from eole.config.inference import resolve_auto_flag
    from eole.modules.quant.autoround_linear import finalize_deferred_autoround_linear
    from eole.utils.logging import logger

    if not isinstance(model, torch.nn.Module):
        return
    finalize_deferred_autoround_linear(model)
    if not resolve_auto_flag(getattr(config, "fuse_decode_gemv", None), auto=extended_graph):
        return
    from eole.triton.bf16_gemv import MIN_GEMV_WEIGHT_ELEMENTS

    gemv_count = 0
    for module in model.modules():
        if (
            type(module) is torch.nn.Linear
            and module.bias is None
            and module.weight.is_cuda
            and module.weight.dtype == torch.bfloat16
            and module.weight.numel() >= MIN_GEMV_WEIGHT_ELEMENTS
        ):
            module.forward = MethodType(_decode_gemv_forward, module)
            gemv_count += 1
    if gemv_count:
        logger.info("Single-row bf16 decode GEMV projections: %d", gemv_count)


def _prepare_marlin_fp8(model, config):
    """Switch the FP8 projections to the Marlin W8A16 kernel when requested."""
    if getattr(config, "fp8_backend", "native") != "marlin" or not isinstance(model, torch.nn.Module):
        return
    from eole.utils.logging import logger

    count = 0
    for module in model.modules():
        if getattr(module, "checkpoint_weight_layout", None) == "compressed_float":
            module.prepare_marlin()
            count += int(module.marlin_qweight is not None)
    if count:
        logger.info("Marlin FP8 W8A16 projections: %d", count)
    else:
        logger.warning("fp8_backend=marlin selected, but this model has no FP8 projections; no effect")
    torch.cuda.empty_cache()


def prepare_inference_projections(model, config):
    """Prepare every fused or quantised projection once, before decoding starts."""
    from eole.modules.moe.hybrid_experts import prepare_hybrid_experts
    from eole.utils.logging import logger

    extended_graph = getattr(getattr(model, "decoder", None), "extended_decode_cuda_graph", False)
    _fuse_residual_and_router(model, config)
    _map_ngram_tables(model, config, extended_graph)
    _prepare_weight_only_experts(model, config, extended_graph)
    dense_quantization = _check_dense_quantization(config)
    _quantize_vocabulary(model, config)
    dense_count = _fuse_layer_projections(model, config, extended_graph, dense_quantization)
    _prepare_decode_gemv(model, config, extended_graph)
    _prepare_marlin_fp8(model, config)
    # Release native dense/head weights before allocating bounded expert banks.
    prepare_hybrid_experts(model, config)
    if getattr(config, "cpu_backend", "native") == "onednn":
        from eole.modules.onednn import prepare_onednn

        count = prepare_onednn(model)
        logger.info("oneDNN CPU FP32 linear projections: %d", count)
    if dense_quantization != "none":
        logger.info("Runtime %s decoder projections: %d (group size 32)", dense_quantization, dense_count)


@dataclass
class _BucketResult:
    """Accumulated scores and predictions of one flushed bucket."""

    scores: list
    estims: list
    predictions: list
    score: float
    estim: float
    words: int
    gold_score: float
    gold_words: int


@dataclass
class _RunTotals:
    """Running totals of one ``_predict`` call, in report order."""

    scores: list = field(default_factory=list)
    estims: list = field(default_factory=list)
    predictions: list = field(default_factory=list)
    score: float = 0
    estim: float = 0
    words: int = 0
    gold_score: float = 0
    gold_words: int = 0

    def add(self, bucket):
        self.scores += bucket.scores
        self.estims += bucket.estims
        self.predictions += bucket.predictions
        self.score += bucket.score
        self.estim += bucket.estim
        self.words += bucket.words
        self.gold_score += bucket.gold_score
        self.gold_words += bucket.gold_words


@contextmanager
def request_settings(predictor, settings, *, scoring=False):
    """Scope overrides to one call on the engine's serialized inference worker."""
    # Audio predictors also derive prefixes and search options from overrides.
    # Record only attributes rebound during setup, keeping decode metrics and caches.
    state = vars(predictor)
    before = state.copy()
    missing = object()
    try:
        try:
            predictor.update_settings(**(settings or {}))
            if scoring:
                predictor.with_scores = True
                predictor.return_gold_log_probs = True
        finally:
            previous = {k: before.get(k, missing) for k, v in state.items() if before.get(k, missing) is not v}
            del before
        yield
    finally:
        for key, value in previous.items():
            if value is missing:
                state.pop(key, None)
            else:
                state[key] = value


class Inference(object):
    """Predict a batch of sentences with a saved model.

    Args:
        model (eole.modules.BaseModel): Model to use for prediction
        vocabs (dict[str, Vocab]): A dict
            mapping each side's Vocab.
        config
        model_config
        device_id
        global_scorer (eole.predict.GNMTGlobalScorer): Prediction
            scoring/reranking object.
        report_score (bool) : Whether to report scores
        logger (logging.Logger or NoneType): Logger.
    """

    # Only fixed, fully valid encoder windows can omit the cross-attention mask.
    all_audio_frames_valid = False

    def _source_padding_mask(self, enc_out, src_len):
        if enc_out is None or (self.data_type == "audio" and self.all_audio_frames_valid):
            return None
        memory = enc_out[0] if isinstance(enc_out, tuple) else enc_out
        return sequence_mask(src_len, memory.size(1)).unsqueeze(1)

    def _prepare_inference_projections(self, config):
        """Prepare every fused or quantised projection once, before decoding."""
        prepare_inference_projections(self.model, config)

    @staticmethod
    def _id_tokenization(config):
        """Return True when any configured transform emits token ids.

        Previously only the last transform's output_type was checked, which
        broke combinations such as huggingface_tokenize (output_type='ids')
        followed by filtertoolong (output_type='text').
        """
        return any(getattr(AVAILABLE_TRANSFORMS.get(t), "output_type", None) == "ids" for t in config.transforms)

    @staticmethod
    def _image_token_ids(model_config):
        """Return the image token id and its optional list the encoder declares."""
        if hasattr(model_config, "encoder") and model_config.encoder is not None:
            return (
                getattr(model_config.encoder, "image_token_id", 10),
                getattr(model_config.encoder, "image_token_id_list", []),
            )
        return 10, []

    def __init__(
        self,
        model,
        vocabs,
        config,  # running_config/predict_config
        model_config,
        device_id=0,
        global_scorer=None,
        report_score=True,
        logger=None,
        return_gold_log_probs=False,
        prepare_projections=True,
    ):

        id_tokenization = self._id_tokenization(config)
        image_token_id, image_token_id_list = self._image_token_ids(model_config)

        self.model = model
        self.extended_greedy_cuda_graph = getattr(config, "extended_greedy_cuda_graph", True)
        self.parallel_gpu = getattr(config, "parallel_gpu", 1)
        if prepare_projections:
            self._prepare_inference_projections(config)

        self._init_vocabs(vocabs, config)

        self._gpu = device_id
        self._use_gpu = device_id > -1
        self._dev = get_device(self._gpu) if self._use_gpu else torch.device("cpu")

        self.dynamic_shapes = config.dynamic_shapes
        self._init_decoding_settings(config)
        self._init_reports_and_filters(config, global_scorer, report_score, logger)

        set_random_seed(config.seed, self._use_gpu)
        self.with_score = config.with_score
        self.estim_only = config.estim_only

        self.return_gold_log_probs = return_gold_log_probs
        self.add_estimator = model_config.add_estimator
        self.estimator_type = model_config.estimator_type
        self.id_tokenization = id_tokenization
        self.image_token_id = image_token_id
        self.image_token_id_list = image_token_id_list

        self.self_attn_backend = config.self_attn_backend
        self._init_dflash2(config)
        self._init_dspark(config, model_config)
        self._init_speculation(config)
        self._init_target_kv(config)

    def _init_vocabs(self, vocabs, config):
        """Resolve every token id the decoder and the reports need."""
        self.vocabs = vocabs
        self._tgt_vocab = vocabs["tgt"]
        self._tgt_eos_idx = [vocabs["tgt"].lookup_token(vocabs.get("specials", {}).get("eos_token", ""))] + [
            vocabs["tgt"].lookup_token(eos_token) for eos_token in config.optional_eos
        ]
        # defaulting to DefaultTokens.PAD might not always work
        self._tgt_pad_idx = vocabs["tgt"].lookup_token(vocabs.get("specials", {}).get("pad_token", DefaultTokens.PAD))
        self._src_pad_idx = vocabs["src"].lookup_token(vocabs.get("specials", {}).get("pad_token", DefaultTokens.PAD))
        self._tgt_bos_idx = vocabs["tgt"].lookup_token(vocabs.get("specials", {}).get("bos_token", ""))
        self._tgt_unk_idx = vocabs["tgt"].lookup_token(vocabs.get("specials", {}).get("unk_token", ""))
        self._tgt_sep_idx = vocabs["tgt"].lookup_token(DefaultTokens.SEP)
        self._tgt_start_with = vocabs["tgt"].lookup_token(vocabs["decoder_start_token"])
        self._tgt_vocab_len = len(self._tgt_vocab)

    def _init_decoding_settings(self, config):
        """Copy the decoding knobs the predict loop reads on every step."""
        self.n_best = config.n_best
        self.max_length = config.max_length
        self.max_length_ratio = config.max_length_ratio
        self.context_length = config.context_length

        self.beam_size = config.beam_size
        self.presence_penalty = getattr(config, "presence_penalty", 0.0)
        self.frequency_penalty = getattr(config, "frequency_penalty", 0.0)
        self.temperature = config.temperature
        self.top_k = config.top_k
        self.top_p = config.top_p

        self.min_length = config.min_length
        self.ban_unk_token = config.ban_unk_token
        self.ratio = config.ratio
        self.stepwise_penalty = config.stepwise_penalty
        self.dump_beam = config.dump_beam
        self.block_ngram_repeat = config.block_ngram_repeat
        self.ignore_when_blocking = set(config.ignore_when_blocking)
        self._exclusion_idxs = {self._tgt_vocab[t] for t in self.ignore_when_blocking}
        self.replace_unk = config.replace_unk
        if self.replace_unk and not self.model.decoder.attentional:
            raise ValueError("replace_unk requires an attentional decoder.")
        self.tgt_file_prefix = config.tgt_file_prefix
        self.phrase_table = config.phrase_table
        self.data_type = config.data_type
        self.verbose = config.verbose
        self.report_time = config.report_time
        self.step0_time = 0.0
        self.warmup_time = []
        self.decode_timings = []

    def _init_reports_and_filters(self, config, global_scorer, report_score, logger):
        """Keep the scorer, the reporting switches and the beam trace."""
        self.global_scorer = global_scorer
        if self.global_scorer.has_cov_pen and not self.model.decoder.attentional:
            raise ValueError("Coverage penalty requires an attentional decoder.")
        self.report_align = config.report_align
        self.gold_align = config.gold_align
        self.report_score = report_score
        self.logger = logger

        self.use_filter_pred = False
        self._filter_pred = None

        # for debugging
        self.beam_trace = self.dump_beam != ""
        self.beam_accum = None
        if self.beam_trace:
            self.beam_accum = {
                "predicted_ids": [],
                "beam_parent_ids": [],
                "scores": [],
                "log_probs": [],
            }

    def _init_dflash2(self, config):
        """Load the external DFlash2 drafter when the config asks for one."""
        self.dflash2 = None
        if not getattr(config, "dflash2_model", None):
            return
        from eole.modules.speculation.dflash2 import DFlash2Adapter

        if config.beam_size != 1 or config.batch_size != 1 or len(config.gpu_ranks) != 1:
            raise ValueError("DFlash2 requires one GPU, batch_size=1 and beam_size=1")
        if config.top_k != 1 and config.temperature != 0:
            raise ValueError("DFlash2 supports greedy decoding only")
        from eole import EOLE_TORCH_COMPILE, EOLE_COMPILE_MODE

        adapter = DFlash2Adapter
        if EOLE_TORCH_COMPILE and EOLE_COMPILE_MODE == "0":
            from eole.modules.speculation.dflash2_graph import DFlash2GraphAdapter

            adapter = DFlash2GraphAdapter
        self.dflash2 = adapter.load(config.dflash2_model, self.model)
        if config.dflash2_quantization == "int8":
            from eole.config.inference import resolve_auto_flag

            extended_graph = getattr(getattr(self.model, "decoder", None), "extended_decode_cuda_graph", False)
            self.dflash2.quantize_projections(
                fuse_kvq=resolve_auto_flag(getattr(config, "fuse_kvq", None), auto=extended_graph),
                fuse_gate=resolve_auto_flag(getattr(config, "fuse_gate", None), auto=extended_graph),
            )

        if EOLE_TORCH_COMPILE and EOLE_COMPILE_MODE == "0":
            start = time()
            captured = self.dflash2.prepare_draft_graph()
            self._log(f"Prepared DFlash2 drafter CUDA graph (captured={captured}) in {time() - start:.2f} s")
        self.model.decoder._dflash2_layer_ids = tuple(self.dflash2.target_layer_ids)
        self.model.decoder._dflash2_window = self.dflash2.cfg.sliding_window
        self.model.decoder._verifier_cache_config["dflash2"] = {
            "layers": self.dflash2.target_layer_ids,
            "window": self.dflash2.cfg.sliding_window,
        }

    def _init_dspark(self, config, model_config):
        """Load the bundled DSpark drafter when the decoder schedules one."""
        self.dspark = None
        if not getattr(config, "dspark", False):
            return
        from eole.modules.speculation.dspark import DSparkDrafter

        loop = getattr(model_config.decoder, "layer_loop", None)
        if loop is None or loop.dspark is None or self.dflash2 is not None:
            raise ValueError("DSpark requires a compatible bundled drafter and no DFlash2 model")
        if config.top_k != 1 and config.temperature != 0:
            raise ValueError("DSpark supports greedy decoding only")
        visits = loop.dspark.target_visits
        if (
            len(visits) < 2
            or visits[0] < 0
            or sorted(set(visits)) != visits
            or visits[-1] != len(self.model.decoder.layer_schedule.layer_ids)
        ):
            raise ValueError("DSpark target visits do not match the decoder schedule")
        self.dspark = DSparkDrafter.load(config.model_path[0], self.model, loop.dspark, config.hf_token)
        self.model.decoder._dspark_visits = tuple(visits[:-1])

    def _init_speculation(self, config):
        """Decide whether drafts are verified in-block, and how many."""
        self.self_speculative_decoding = bool(
            getattr(config, "self_speculative_decoding", False) or self.dflash2 is not None or self.dspark is not None
        )
        self.self_speculative_num_tokens = (
            self.dflash2.block_size - 1
            if self.dflash2 is not None
            else max(1, int(getattr(config, "self_speculative_num_tokens", 1)))
        )
        if self.dspark is not None:
            self.self_speculative_num_tokens = (
                min(config.self_speculative_num_tokens, self.dspark.block_size - 1)
                if "self_speculative_num_tokens" in config.model_fields_set
                else self.dspark.block_size - 1
            )

    def _init_target_kv(self, config):
        """Switch the target KV cache to FP8 when the config asks for it."""
        self.fp8_target_kv = getattr(config, "kv_cache_dtype", "native") == "fp8_e4m3"
        scales = getattr(config, "kv_cache_scales", None)
        if self.fp8_target_kv:
            from eole.modules.attention.fp8_kv import configure_fp8_cache

            if self.parallel_gpu != 1 or config.batch_size != 1 or config.beam_size != 1:
                raise ValueError("FP8 KV requires a single GPU, batch_size=1, and beam_size=1")
            if self.self_speculative_decoding and self.self_speculative_num_tokens > 15:
                raise ValueError("FP8 KV supports verification blocks of at most 16 tokens")
            configure_fp8_cache(self.model.decoder, next(self.model.parameters()), scales)
        elif scales is not None:
            raise ValueError("kv_cache_scales requires kv_cache_dtype=fp8_e4m3")

    def _configure_decode_strategy(self, decode_strategy):
        """Apply the runner's parallelism and static-shape policy to the strategy."""
        from eole import EOLE_TORCH_COMPILE

        decode_strategy.parallel_gpu = getattr(self, "parallel_gpu", 1)
        if self.dynamic_shapes is not None:
            decode_strategy.static_batch_size = not self.dynamic_shapes
        else:
            decode_strategy.static_batch_size = EOLE_TORCH_COMPILE

    def _warmup_position_embeddings(self, emb):
        """Return the rope embeddings of the warmup step, or None without a table."""
        current_step = self.model.decoder.cache_seqlens[0]
        pos_ids_1d = current_step + torch.arange(1, device=emb.device)
        if self.model.decoder.rope.cos_sin is not None:
            return self.model.decoder.rope.cos_sin[pos_ids_1d]
        return None

    def _log_inference_backends(self, speculative=False):
        from eole import EOLE_TORCH_COMPILE, EOLE_COMPILE_MODE
        from eole.utils.inference_backends import inference_backend_summary

        signature = (
            id(self.model),
            EOLE_TORCH_COMPILE,
            EOLE_COMPILE_MODE,
            speculative,
            getattr(self, "self_speculative_num_tokens", 0),
        )
        if getattr(self, "_backend_log_signature", None) == signature:
            return
        for line in inference_backend_summary(
            self.model,
            EOLE_TORCH_COMPILE,
            EOLE_COMPILE_MODE,
            speculative,
            getattr(self, "self_speculative_num_tokens", 0),
        ):
            self._log(line)
        self._backend_log_signature = signature

    def _log(self, msg):
        if self.logger:
            self.logger.info(msg)
        else:
            from eole.utils.logging import logger

            logger.info(msg)

    def _gold_score(self, batch, enc_out, src_len, enc_final_hs, batch_size, src):
        if "tgt" in batch.keys() and not self.tgt_file_prefix:
            gs, glp = self._score_target(batch, enc_out, src_len)
            self.model.decoder.init_state(src=src, enc_out=enc_out, enc_final_hs=enc_final_hs)
        else:
            gs = [0] * batch_size
            glp = None
        return gs, glp

    def update_settings(self, **kwargs):
        # we probably would need some validation at some point
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)

    def _predict(
        self,
        infer_iter,
        transform=None,
        attn_debug=False,
        align_debug=False,
        phrase_table="",
        streamer=None,
    ):
        """Predict content of ``src`` and get gold scores from ``tgt``.

        Args:
            infer_iter: tensored batch iterator from DynamicDatasetIter
            attn_debug (bool): enables the attention logging
            align_debug (bool): enables the word alignment logging
            streamer (GenerationStreamer, optional): If provided, tokens are
                streamed to the streamer as they are generated.  Only
                supported for ``GeneratorLM`` (decoder-only models).

        Returns:
            (`list`, `list`)

            * all_scores is a list of `batch_size` lists of `n_best` scores
            * all_predictions is a list of `batch_size` lists
                of `n_best` predictions
        """
        transform_pipe = TransformPipe.build_from([transform[name] for name in transform]) if transform else None
        prediction_builder = PredictionBuilder(
            self.vocabs,
            self.n_best,
            self.replace_unk,
            self.phrase_table,
            self._tgt_eos_idx,
            self.id_tokenization,
        )

        counter = count(1)
        totals = _RunTotals()

        start_time = time()
        self.step0_time = []
        self.warmup_time = []
        self.decode_timings = []

        self.output_limit_reached = False
        src_tokens = 0

        # The iterator assigns indices before length sorting, restarting at
        # each bucket. Filtering can shrink or skip whole buckets, so only
        # the iterator's bucket ID determines where to restore row order.
        for _, batches in groupby(infer_iter, key=lambda item: item[1]):
            bucket_predictions = []
            for batch, _ in batches:
                src_tokens += batch["srclen"].sum()
                batch_data = self.predict_batch(batch, attn_debug, streamer=streamer)

                predictions = prediction_builder.from_batch(batch_data)
                if self._needs_retranslation(batch):
                    predictions = self._retranslate(predictions, batch, prediction_builder, attn_debug)

                # PredictionBuilder has removed terminal EOS. Count model tokens
                # before reverse transforms turn them into text.
                if any(len(p.pred_sents[0]) >= self.max_length for p in predictions):
                    self.output_limit_reached = True
                bucket_predictions += predictions

            totals.add(
                self._process_bucket(bucket_predictions, batch, transform_pipe, counter, attn_debug, align_debug)
            )

        # Freeze the clock before reporting: scoring is not prediction work.
        end_time = time()

        if self.report_score and src_tokens > 0:
            self._report_predictions(totals, batch)

        if self.report_time:
            self._report_timing(totals, src_tokens, end_time - start_time)

        if self.dump_beam:
            self._dump_beam()

        return totals.scores, totals.estims, totals.predictions

    def _needs_retranslation(self, batch):
        """Only encoder-decoder models retranslate along document separators."""
        is_seq2seq = (
            getattr(self.model, "encoder", None) is not None and getattr(self.model, "decoder", None) is not None
        )
        return (
            is_seq2seq and self._tgt_sep_idx != self._tgt_unk_idx and (batch["src"] == self._tgt_sep_idx).any().item()
        )

    def _retranslate(self, translations, batch, prediction_builder, attn_debug):
        """Here we handle the cases of mismatch in number of segments
        between source and target. We re-translate seg by seg."""
        trans_copy = deepcopy(translations)
        for j, trans in enumerate(translations):
            if (trans.src == self._tgt_sep_idx).sum().item() != trans.pred_sents[0].count(DefaultTokens.SEP):
                self._log("Mismatch in number of ((newline))")

                # we rebuild a small batch made of the sub-segments
                # in the long segment.
                idx = (trans.src == self._tgt_sep_idx).nonzero()

                sub_src = []
                start_idx = 0
                for i in range(len(idx)):
                    end_idx = idx[i]
                    sub_src.append(trans.src[start_idx:end_idx])
                    start_idx = end_idx + 1
                end_idx = trans.src.ne(self._tgt_pad_idx).sum() - 1

                sub_src.append(trans.src[start_idx:end_idx])
                t_sub_src = pad_sequence(sub_src, batch_first=True, padding_value=self._tgt_pad_idx)
                t_sub_src_len = t_sub_src.ne(self._tgt_pad_idx).sum(1)
                t_sub_src_ind = [i for i in range(len(sub_src))]

                device = batch["src"].device
                t_sub_batch = {
                    "src": t_sub_src.to(device),
                    "srclen": t_sub_src_len.to(device),
                    "ind_in_bucket": t_sub_src_ind,
                }
                # new sub-batch ready to be predicted
                sub_data = self.predict_batch(t_sub_batch, attn_debug)
                sub_trans = prediction_builder.from_batch(sub_data)

                # we re-insert the sub-batch in the initial predictions
                nbest = len(sub_trans[0].pred_sents)
                combined = [[] for _ in range(nbest)]

                for sub_tr in sub_trans:
                    for i in range(nbest):
                        combined[i].extend(
                            [tok for tok in sub_tr.pred_sents[i] if tok != DefaultTokens.SEP] + [DefaultTokens.SEP]
                        )

                trans_copy[j].pred_sents = [seq[:-1] for seq in combined]

        return trans_copy

    def _process_bucket(self, bucket_predictions, batch, transform_pipe, counter, attn_debug, align_debug):
        """Turn one flushed bucket into scores and printable n-best lists."""
        result = _BucketResult([], [], [], 0, 0, 0, 0, 0)
        bucket_predictions = sorted(bucket_predictions, key=lambda x: x.ind_in_bucket)
        for trans in bucket_predictions:
            result.scores += [trans.pred_scores[: self.n_best]]
            if len(trans.pred_scores) > 0:
                result.score += trans.pred_scores[0]
            result.estims += [trans.estim[: self.n_best]]
            result.estim += trans.estim[0]
            result.words += len(trans.pred_sents[0])
            if "tgt" in batch.keys():
                result.gold_score += trans.gold_score
                result.gold_words += len(trans.gold_sent) + 1

            result.predictions += [self._n_best_strings(trans, transform_pipe)]

            if self.verbose:
                self._log_verbose_translation(trans, counter)

            if attn_debug:
                self._log_attention_matrix(trans)

            if align_debug:
                self._log_alignment_matrix(trans)

        return result

    def _n_best_strings(self, trans, transform_pipe):
        """Return the n-best strings of one hypothesis, aligned if asked."""
        if self.id_tokenization:
            n_best_preds = trans.pred_sents[: self.n_best]
        else:
            n_best_preds = [" ".join(pred) for pred in trans.pred_sents[: self.n_best]]

        if self.report_align:
            align_pharaohs = [build_align_pharaoh(align) for align in trans.word_aligns[: self.n_best]]
            n_best_preds_align = [" ".join(align[0]) for align in align_pharaohs]
            n_best_preds = [
                pred + DefaultTokens.ALIGNMENT_SEPARATOR + align
                for pred, align in zip(n_best_preds, n_best_preds_align)
            ]

        if transform_pipe is not None:
            n_best_preds = transform_pipe.batch_apply_reverse(n_best_preds)

        return n_best_preds

    def _log_verbose_translation(self, trans, counter):
        """Log one translated hypothesis with its source tokens."""
        voc_src = self.vocabs["src"].ids_to_tokens
        srcs = [voc_src[tok] for tok in trans.src[: trans.srclen]]
        sent_number = next(counter)
        output = trans.log(sent_number, src_raw=srcs)
        self._log(output)

    def _log_attention_matrix(self, trans):
        """Log the attention matrix of the first hypothesis."""
        voc_src = self.vocabs["src"].ids_to_tokens
        preds = trans.pred_sents[0]
        preds.append(DefaultTokens.EOS)
        attns = trans.attns[0].tolist()
        if self.data_type == "text":
            srcs = [voc_src[tok] for tok in trans.src[: trans.srclen].tolist()]
        else:
            srcs = [str(item) for item in range(len(attns[0]))]
        output = report_matrix(srcs, preds, attns)
        self._log(output)

    def _log_alignment_matrix(self, trans):
        """Log the word alignment matrix of the first hypothesis."""
        voc_src = self.vocabs["src"].ids_to_tokens
        if self.gold_align:
            tgts = trans.gold_sent
        else:
            tgts = trans.pred_sents[0]
        align = trans.word_aligns[0].tolist()
        if self.data_type == "text":
            srcs = [voc_src[tok] for tok in trans.src[: trans.srclen].tolist()]
        else:
            srcs = [str(item) for item in range(len(align[0]))]
        output = report_matrix(srcs, tgts, align)
        self._log(output)

    def _report_predictions(self, totals, batch):
        """Log the prediction, estimator and gold scores of the run."""
        msg = self._report_score("PRED", totals.score, len(totals.scores))
        self._log(msg)
        msg = self._report_score("ESTIM", totals.estim, len(totals.estims))
        self._log(msg)
        if "tgt" in batch.keys() and not self.tgt_file_prefix:
            msg = self._report_score("GOLD", totals.gold_score, len(totals.scores))
            self._log(msg)

    def _report_timing(self, totals, src_tokens, total_time):
        """Log the step-0, decode and throughput numbers of the run."""
        step0 = sum(self.step0_time)
        warmup = sum(self.warmup_time)
        decoding_time = total_time - step0 - warmup
        if step0 != 0:
            self._log("Step 0 time (s): %.2f" % step0)
            self._log("Enc/Step 0 tokens / sec: %.1f" % (src_tokens / step0))
        if len(totals.predictions) > 0:
            self._log("Subsequent prediction time including all (s): %.2f" % decoding_time)
            self._log("Average prediction time (ms): %.1f" % (decoding_time / len(totals.predictions) * 1000))
            self._log_decode_rate(totals.words, decoding_time)
            self._log("pred_words_total: %.1f" % (totals.words))

    def _log_decode_rate(self, pred_words_total, decoding_time):
        """Log the measured decode rate, falling back to the legacy estimate."""
        if self.decode_timings:
            decode_tokens = sum(tokens for tokens, _ in self.decode_timings)
            decode_seconds = sum(seconds for _, seconds in self.decode_timings)
            self._log("Decode time (first to last token, s): %.6f" % decode_seconds)
            self._log("Decode tokens (excluding first, including EOS): %d" % decode_tokens)
            self._log("Tokens per second: %.1f" % (decode_tokens / decode_seconds if decode_seconds > 0 else 0.0))
            self._log(
                "Prediction tokens per second (legacy, including overhead): %.1f"
                % (pred_words_total / decoding_time if decoding_time > 0 else 0.0)
            )
        else:
            self._log("Tokens per second: %.1f" % (pred_words_total / decoding_time))

    def _dump_beam(self):
        """Write the beam trace of the run to ``dump_beam``."""
        import json

        json.dump(
            self.predictor.beam_accum,
            codecs.open(self.dump_beam, "w", "utf-8"),
        )

    def _record_decode_timing(self, predictions, seconds):
        # Count delivered first-best model token IDs, including terminal EOS.
        # Prefill produced the first token of each sequence outside this interval.
        tokens = sum(max(hypotheses[0].numel() - 1, 0) for hypotheses in predictions if hypotheses)
        self.decode_timings.append((tokens, seconds))

    def _score(self, infer_iter):
        self.with_scores = True
        score_res = []
        processed_bucket = {}
        prev_bucket_idx = 0
        for batch, bucket_idx in infer_iter:
            if bucket_idx != prev_bucket_idx:
                prev_bucket_idx = bucket_idx
                score_res += [item for _, item in sorted(processed_bucket.items())]
                processed_bucket = {}
            batch_data = self.predict_batch(batch, attn_debug=False, scoring=True)
            batch_gold_scores = batch_data["gold_score"].cpu().float().numpy().tolist()
            batch_tgt_lengths = batch["tgtlen"].cpu().numpy().tolist()
            batch_inds_in_bucket = batch["ind_in_bucket"]
            if self.return_gold_log_probs:
                batch_gold_log_probs = batch_data["gold_log_probs"].cpu().float().numpy().tolist()
            else:
                batch_gold_log_probs = [None for i, _ in enumerate(batch_inds_in_bucket)]
            for i, ind in enumerate(batch_inds_in_bucket):
                processed_bucket[ind] = [
                    batch_gold_scores[i],
                    batch_gold_log_probs[i],
                    batch_tgt_lengths[i],
                ]
        if processed_bucket:
            score_res += [item for _, item in sorted(processed_bucket.items())]
        return score_res

    def _align_pad_prediction(self, predictions, bos, pad):
        """
        Padding predictions in batch and add BOS.

        Args:
            predictions (List[List[Tensor]]): `(batch, n_best,)`, for each src
                sequence contain n_best tgt predictions all of which ended with
                eos id.
            bos (int): bos index to be used.
            pad (int): pad index to be used.

        Return:
            batched_nbest_predict (torch.LongTensor): `(batch, n_best, tgt_l)`
        """
        dtype, device = predictions[0][0].dtype, predictions[0][0].device
        flatten_tgt = [best.tolist() for bests in predictions for best in bests]
        paded_tgt = torch.tensor(
            list(zip_longest(*flatten_tgt, fillvalue=pad)),
            dtype=dtype,
            device=device,
        ).T
        bos_tensor = torch.full([paded_tgt.size(0), 1], bos, dtype=dtype, device=device)
        full_tgt = torch.cat((bos_tensor, paded_tgt), dim=-1)
        batched_nbest_predict = full_tgt.view(len(predictions), -1, full_tgt.size(-1))  # (batch, n_best, tgt_l)
        return batched_nbest_predict

    def _report_score(self, name, score_total, nb_sentences):
        # In the case of length_penalty = none we report the total logprobs
        # divided by the number of sentence to get an approximation of the
        # per sentence logprob. We also return the corresponding ppl
        # When a length_penalty is used eg: "avg" or "wu" since logprobs
        # are normalized per token we report the per line per token logprob
        # and the corresponding "per word perplexity"
        if nb_sentences == 0:
            msg = "%s No predictions" % (name,)
        else:
            score = score_total / nb_sentences
            try:
                ppl = exp(-score_total / nb_sentences)
            except OverflowError:
                ppl = float("inf")
            msg = "%s SCORE: %.4f, %s PPL: %.2f NB SENTENCES: %d" % (
                name,
                score,
                name,
                ppl,
                nb_sentences,
            )
        return msg

    def _graph_select_greedy(self, hidden):
        log_probs = log_softmax(self.model.generator(hidden.squeeze(1)), dim=-1)
        ids = log_probs.argmax(-1, keepdim=True)
        return ids, log_probs.gather(1, ids)

    def _decode_and_generate(
        self,
        decoder_in,
        enc_out,
        src_len,
        step=None,
        return_attn=False,
        images=None,
        return_hidden=False,
        return_all_hidden=False,
        profile_events=None,
        graph_greedy=False,
    ):

        # Decoder forward, takes [batch, tgt_len, nfeats] as input
        # and [batch, src_len, hidden] as enc_out
        # in case of inference tgt_len = 1, batch = beam times batch_size
        # in case of Gold Scoring tgt_len = actual length, batch = 1 batch
        # we still rely on src_len here because updated at each beam search step
        src_pad_mask = self._source_padding_mask(enc_out, src_len)

        if images is not None and step == 0:
            emb, pos_ids_2d = self.model.embed_vision_language_features(decoder_in, images=images)
            image_locations = decoder_in == self.image_token_id
            if self.image_token_id_list is not None:
                extra_ids = torch.tensor(self.image_token_id_list, device=decoder_in.device)
                image_locations = image_locations | torch.isin(decoder_in, extra_ids)
        else:
            emb = self.model.tgt_emb(decoder_in, step=step)
            pos_ids_2d = None
            image_locations = None

        tgt_pad_mask = decoder_in.eq(self._tgt_pad_idx).unsqueeze(1)  # [B, 1, T_tgt]
        if step is not None and step > 0:
            # Generated tokens are real cache inputs, even if their ID equals
            # PAD. Sequential decode already consumes them; a multi-token
            # verifier must not turn those same inputs into GDN no-ops.
            tgt_pad_mask = torch.zeros_like(tgt_pad_mask)
        # Host-side flag for the decoder graph guard: the graphed greedy path only
        # sees all-false masks on generated steps, so it costs no device read.
        # Every other caller passes None and lets the decoder check the mask.
        tgt_pad_any = False if graph_greedy else None

        if step == 0:
            self.model.decoder._init_cache(emb, tgt_pad_mask, enc_out=enc_out)

        decoder_events = None
        if profile_events is not None:
            decoder_events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            decoder_events[0].record()
        graph_options = {"greedy_sampler": self._graph_select_greedy} if graph_greedy else {}
        dec_out, dec_attn = self.model.decoder(
            emb,
            enc_out=enc_out,
            step=step,
            return_attn=self.global_scorer.has_cov_pen or return_attn,
            src_pad_mask=src_pad_mask,
            tgt_pad_mask=tgt_pad_mask,
            image_locations=image_locations,
            pos_ids_2d=pos_ids_2d,
            # Pass raw token IDs so _forward_chunked_prefill can compute
            # rolling cache keys for the prefill KV cache.
            src_ids=(decoder_in if step == 0 or getattr(self.model.decoder, "requires_token_ids", False) else None),
            tgt_pad_any=tgt_pad_any,
            **graph_options,
        )

        if decoder_events is not None:
            decoder_events[1].record()
            profile_events.setdefault("verify_decoder", []).append(decoder_events)

        if "greedy_selection" in dec_attn:
            return dec_attn["greedy_selection"], None

        if self.dflash2 is not None:
            self._dflash2_features = dec_attn["dflash2_features"]
        if getattr(self, "dspark", None) is not None:
            self._dspark_features = dec_attn["dspark_features"]

        # Generator forward.
        all_hidden = dec_out if return_all_hidden else None
        if "std" in dec_attn:
            attn = dec_attn["std"]
        else:
            attn = None
        if step == 0 and dec_out.dim() == 3 and dec_out.size(1) > 1:
            dec_out = dec_out[:, -1:, :]
        vocab_events = None
        if profile_events is not None:
            vocab_events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            vocab_events[0].record()
        scores = self.model.generator(dec_out.squeeze(1))
        log_probs = log_softmax(scores, dim=-1)  # we keep float16 if FP16
        if vocab_events is not None:
            vocab_events[1].record()
            profile_events.setdefault("verify_vocab", []).append(vocab_events)
        # returns [(batch_size x beam_size), vocab_size]
        if return_hidden:
            if return_all_hidden:
                return log_probs, attn, dec_out, all_hidden
            return log_probs, attn, dec_out
        return log_probs, attn

    def predict_batch(self, batch, attn_debug, streamer=None):
        """Predict a batch of sentences."""
        raise NotImplementedError

    def _score_target(self, batch, enc_out, src_len):
        raise NotImplementedError

    def report_results(
        self,
        gold_score,
        gold_log_probs,
        batch,
        batch_size,
        decode_strategy,
        estim,
    ):
        results = {
            "predictions": None,
            "scores": None,
            "attention": None,
            "estim": None,
            "n_text_tokens": None,
            "batch": batch,
            "gold_score": gold_score,
            "gold_log_probs": gold_log_probs,
        }

        if self.report_align:
            results["alignment"] = self._align_forward(batch, decode_strategy.predictions)
        else:
            results["alignment"] = [[] for _ in range(batch_size)]
        preds = []
        scores = []
        attns = []
        sorted_estim = []
        sorted_n_text_tokens = []

        for sublist_estim, sublist_scores, sublist_preds, sublist_attns, sublist_ntok in zip(
            estim,
            decode_strategy.scores,
            decode_strategy.predictions,
            decode_strategy.attention,
            decode_strategy.n_text_tokens,
        ):

            # key_fn = lambda x: x[3]  # tri sur estimation
            # key_fn = lambda x: x[0]  # tri sur xentropy

            # use a pareto like instead of one of the score above.
            def key_fn(t):
                CE = float(t[0])
                E = float(t[3])
                # Count how many sentences this sentence dominates within the set
                dominates_count = sum(
                    1
                    for other in zip(sublist_scores, sublist_preds, sublist_attns, sublist_estim)
                    if other is not t
                    and float(other[0]) <= CE
                    and float(other[3]) <= E
                    and (float(other[0]) < CE or float(other[3]) < E)
                )
                # Return tuple: first dominates_count, then E
                return (dominates_count, E)

            sorted_tuples = sorted(
                zip(sublist_scores, sublist_preds, sublist_attns, sublist_estim, sublist_ntok),
                key=key_fn,
                reverse=True,
            )

            if len(sorted_tuples) == 0:
                scores = decode_strategy.scores
                preds = decode_strategy.predictions
                attns = decode_strategy.attention
                sorted_estim = estim
                sorted_n_text_tokens = decode_strategy.n_text_tokens
            else:
                scores.append([item[0] for item in sorted_tuples])
                preds.append([item[1] for item in sorted_tuples])
                attns.append([item[2] for item in sorted_tuples])
                sorted_estim.append([item[3] for item in sorted_tuples])
                sorted_n_text_tokens.append([item[4] for item in sorted_tuples])

        results["scores"] = scores
        results["predictions"] = preds
        results["attention"] = attns
        results["estim"] = sorted_estim
        results["n_text_tokens"] = sorted_n_text_tokens
        return results
