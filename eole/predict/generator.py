from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence
from eole.predict.inference import Inference
from eole.constants import ModelType
from eole.predict.decode_strategy import build_decode_strategy
from eole.predict.greedy_search import GreedySearchLM
from eole.utils.misc import tile
from eole import EOLE_TORCH_COMPILE, EOLE_COMPILE_MODE
from eole.modules.gdn.gated_delta_net import GatedDeltaNet
from eole.utils.tensor_parallel import broadcast_from_rank_zero
from time import time, perf_counter


@dataclass
class _DecodingPlan:
    """Which decoding path a batch takes, decided before the loop starts."""

    speculative: bool
    graph_greedy: bool
    full_chunk_only: bool
    verify_len: int
    dspark: object
    block_drafter: object


@dataclass
class _DecodeLoopState:
    """Mutable state of the decode loop, threaded through its steps."""

    src: object
    src_len: object
    batch: dict
    decode_strategy: object
    plan: _DecodingPlan
    fn_tile: object
    prefill_length: int
    parallel_paths: int
    streamer: object
    beg_time: float = 0.0
    decode_start: object = None
    step: int = 0
    hidden: object = None
    hidden_position: object = None
    pending_spec: object = None


class GeneratorLM(Inference):
    dflash2 = None

    @classmethod
    def validate_task(cls, task):
        if task != ModelType.DECODER:
            raise ValueError(f"GeneratorLM does not support task {task}." f" Tasks supported: {ModelType.DECODER}")

    def _align_forward(self, batch, predictions):
        """
        For a batch of input and its prediction, return a list of batch predict
        alignment src indice Tensor in size ``(batch, n_best,)``.
        """
        raise NotImplementedError

    def predict_batch(self, batch, attn_debug, scoring=False, streamer=None):
        """Predict a batch of sentences.

        Args:
            batch: Batch of source data.
            attn_debug (bool): Whether to return attention weights.
            scoring (bool): Whether to run in scoring mode.
            streamer (GenerationStreamer, optional): If provided, tokens are
                pushed to the streamer at each decoding step to enable
                token-by-token output streaming.
        """
        batch_size = batch["srclen"].size(0)
        max_length = 0 if scoring else self.max_length
        with torch.no_grad():
            decode_strategy = build_decode_strategy(self, batch_size, max_length, attn_debug, language_model=True)
            return self._predict_batch_with_strategy(batch, decode_strategy, streamer=streamer)

    @classmethod
    def split_src_to_prevent_padding(cls, src, src_len):
        min_len_batch = torch.min(src_len).item()
        target_prefix = None
        if min_len_batch > 0 and min_len_batch < src.size(1):
            target_prefix = src[:, min_len_batch:]
            src = src[:, :min_len_batch]
            src_len[:] = min_len_batch
        return src, src_len, target_prefix

    def tile_to_beam_size_after_initial_step(self, fn_tile, log_probs):
        if fn_tile is not None:
            log_probs = fn_tile(log_probs)
            self.model.decoder.map_state(fn_tile)
        return log_probs

    # Not used for now but might be better to run warmup at model loading
    # at least for batch size 1 - would avoid to do it at first request
    def warmup_compile(self):
        """Optional warmup of the configured compile path, with temporary caches.

        Bound programs compile here without capturing graphs. Capture uses
        actual decode calls. This method is not used by the streaming worker
        initializer.
        """
        if not EOLE_TORCH_COMPILE:
            return
        if not hasattr(self.model, "decoder") or self.model.decoder is None:
            return
        decoder = self.model.decoder
        if (
            getattr(decoder, "uses_layer_loop", False) is True
            or getattr(decoder, "has_extended_cache", False)
            or getattr(decoder, "residual_mixer", None) is not None
        ):
            # Every one of these caches is sized from the real prompt.
            return
        device = self._dev
        try:
            dtype = next(self.model.parameters()).dtype
        except StopIteration:
            return

        H = decoder.hidden_size
        # Single sequence, single token — the shape used by the decode loop.
        dummy_emb = torch.zeros(1, 1, H, device=device, dtype=dtype)
        dummy_pad_mask = torch.zeros(1, 1, 1, dtype=torch.bool, device=device)
        decoder.kvcache_maxsize = self.max_length
        with torch.no_grad():
            decoder._init_cache(dummy_emb, dummy_pad_mask)
            try:
                if EOLE_COMPILE_MODE in ("0", "1"):
                    decoder._compile_decoder(emb=dummy_emb, tgt_pad_mask=dummy_pad_mask)
                elif EOLE_COMPILE_MODE == "2" and decoder._can_replay_decoder(
                    dummy_emb, {"tgt_pad_mask": dummy_pad_mask}, for_warmup=True
                ):
                    decoder._compile_decoder(emb=dummy_emb, tgt_pad_mask=dummy_pad_mask)
                elif EOLE_COMPILE_MODE in ("2", "3") and not decoder._can_replay_decoder(
                    dummy_emb, {"tgt_pad_mask": dummy_pad_mask}, for_warmup=True
                ):
                    positions = decoder.rope.cos_sin[:1] if decoder.rope.cos_sin is not None else None
                    decoder.transformer_layers[0]._compile_decoder(
                        dummy_emb, position_embeddings=positions, cache_seqlens=decoder.cache_seqlens
                    )
            finally:
                decoder._disable_cache()

    def _warmup_prefill(self, src, src_len, *, speculative, decode_strategy=None, fn_tile=None):
        """Prepare lazy prefill kernels without retaining prompt or MTP state.

        Decode/verifier warmup uses different sequence shapes and does not
        initialize prefill Triton kernels or the MTP prefix projection. Keep
        that first-use cost in warmup, rather than in the step-0 measurement.
        """
        # Do not double prefill on every growing chat turn. These lazy native
        # kernels need first-use preparation, not a full prompt-shape cache.
        return_attn = getattr(decode_strategy, "return_attention", False)
        key = (src.size(0), src.device, speculative, self.beam_size, return_attn)
        warmed = getattr(self, "_warmed_prefill_layouts", set())
        if key in warmed:
            return
        decoder = self.model.decoder
        prefix_cache = getattr(decoder, "_prefill_cache", None)
        decoder._prefill_cache = None
        try:
            # Preparation must not change sampling's random-number stream.
            with torch.random.fork_rng(devices=[src.device] if src.is_cuda else []):
                decoded = self._decode_and_generate(
                    src,
                    None,
                    src_len=src_len,
                    step=0,
                    return_attn=return_attn,
                    return_hidden=speculative,
                    return_all_hidden=speculative,
                )
                if speculative and getattr(self, "dflash2", None) is not None:
                    self.dflash2.reset()
                    self.dflash2.set_context(self._dflash2_features, src.size(1) - self._dflash2_features.size(1))
                    self.dflash2.draft(
                        self.model, decoded[0].argmax(-1).reshape(1, 1), src.size(1), self.self_speculative_num_tokens
                    )
                if (
                    speculative
                    and getattr(self, "dflash2", None) is None
                    and getattr(self.model.mtp_heads[0], "emb_norm", None) is not None
                ):
                    self.model.init_mtp_cache(decoded[3], src, self.max_length)
                if decode_strategy is not None:
                    # Selection also initializes lazy CUDA code on first use.
                    # A private copy leaves the real strategy unadvanced.
                    strategy = deepcopy(decode_strategy)
                    log_probs = fn_tile(decoded[0]) if fn_tile is not None else decoded[0]
                    strategy.advance(log_probs, decoded[1])
        finally:
            if speculative:
                self.model.clear_mtp_cache()
                if getattr(self, "dflash2", None) is not None:
                    self.dflash2.reset()
                    self._dflash2_features = None
            decoder._disable_cache()
            decoder._prefill_cache = prefix_cache
        warmed.add(key)
        self._warmed_prefill_layouts = warmed

    def _warmup_speculative_decoder(self, emb, verify_len):
        """Prepare the full verifier; mode-0 single-GPU tails remain eager.

        Other compile modes and tensor parallel retain their existing warmup.
        Prefill reinitializes temporary state after this warmup.
        """
        decoder = self.model.decoder
        linear_layers = [
            module
            for module in decoder.modules()
            if isinstance(module, GatedDeltaNet)
            and module.conv_state is not None
            and module.recurrent_state is not None
        ]
        full_chunk_only = getattr(decoder, "_full_chunk_verifier", False) is True
        lengths = (verify_len,) if full_chunk_only and verify_len > 1 else range(verify_len, 1, -1)
        for length in lengths:
            dummy = torch.zeros(emb.size(0), length, decoder.hidden_size, device=emb.device, dtype=emb.dtype)
            mask = torch.zeros(emb.size(0), 1, length, device=emb.device, dtype=torch.bool)
            try:
                for layer in linear_layers:
                    layer.begin_speculation(length)
                decoder._speculative_forward = True
                decoder(dummy, enc_out=None, step=1, return_attn=False, tgt_pad_mask=mask)
            finally:
                decoder._speculative_forward = False
                for layer in linear_layers:
                    layer.end_speculation()
        if full_chunk_only:
            return
        dummy = torch.zeros(emb.size(0), 1, decoder.hidden_size, device=emb.device, dtype=emb.dtype)
        mask = torch.zeros(emb.size(0), 1, 1, device=emb.device, dtype=torch.bool)
        if decoder._can_replay_decoder(dummy, {"tgt_pad_mask": mask}, for_warmup=True):
            decoder._replay_decoder(dummy, {"tgt_pad_mask": mask}, capture=False)

    def _predict_batch_with_strategy(self, batch, decode_strategy, streamer=None):
        try:
            return self._predict_batch_with_strategy_impl(batch, decode_strategy, streamer=streamer)
        except Exception:
            if getattr(self, "dflash2", None) is not None:
                self.dflash2.reset()
                self._dflash2_features = None
            if getattr(self, "dspark", None) is not None:
                self.dspark.reset()
                self._dspark_features = None
            # Restore request-local MTP attention state even if prefill,
            # drafting, compilation, or streaming failed before normal cleanup.
            if hasattr(self.model, "clear_mtp_cache"):
                self.model.clear_mtp_cache()
            decoder = self.model.decoder
            decoder._speculative_forward = False
            for module in decoder.modules():
                if isinstance(module, GatedDeltaNet):
                    module.discard_speculation()
            decoder._disable_cache()
            raise

    def _predict_batch_with_strategy_impl(self, batch, decode_strategy, streamer=None):
        """Predict a batch of sentences step by step using cache.

        Args:
            batch: a batch of sentences, yield by data iterator.
            decode_strategy (DecodeStrategy): A decode strategy to use for
                generate prediction step by step.
            streamer (GenerationStreamer, optional): If provided, each newly
                generated token (for the first sequence) is pushed to the
                streamer at every decoding step so that callers can consume
                partial results before generation is complete.

        Returns:
            results (dict): The prediction results.
        """
        self._configure_decode_strategy(decode_strategy)

        # (0) Prep the components of the search.
        parallel_paths = decode_strategy.parallel_paths  # beam_size
        # Clear previous-request policy before optional gold scoring.
        self.model.decoder._decode_graph_request_allowed = False
        self.model.decoder._verify_graph_request_allowed = False
        batch_size = len(batch["srclen"])
        self._check_decoder_constraints(batch, decode_strategy, batch_size, parallel_paths)

        # (1) check if we use left padding or not
        src, src_len, target_prefix = self._prepare_sources(batch)

        # (2) init decoder
        self.model.decoder.init_state()  # noop for Transformer
        gold_score, gold_log_probs = self._gold_score(batch, None, src_len, None, batch_size, src)

        # (3) prep decode_strategy. Possibly repeat src objects.
        fn_tile, src, prefill_length, looped = self._initialize_strategy(
            decode_strategy, src, src_len, target_prefix, batch_size, parallel_paths
        )
        plan = self._decide_decoding_path(batch, decode_strategy, batch_size, parallel_paths, looped)

        # (4) warmup for Torch compile
        if self._warmup_required(looped):
            self._warmup_decoder(batch, decode_strategy, src, src_len, fn_tile, plan)

        self._log_inference_backends(speculative=plan.speculative)

        # (5) Start the decoding loop with timers
        if not self.estim_only:
            state = _DecodeLoopState(
                src=src,
                src_len=src_len,
                batch=batch,
                decode_strategy=decode_strategy,
                plan=plan,
                fn_tile=fn_tile,
                prefill_length=prefill_length,
                parallel_paths=parallel_paths,
                streamer=streamer,
            )
            self._decode_loop(state)

        estim = self._estimate(src, decode_strategy, batch_size, parallel_paths)

        return self.report_results(
            gold_score,
            gold_log_probs,
            batch,
            batch_size,
            decode_strategy,
            estim,
        )

    def _check_decoder_constraints(self, batch, decode_strategy, batch_size, parallel_paths):
        """Refuse requests the decoder's cache layout cannot serve."""
        if getattr(self.model.decoder, "has_extended_cache", False) and (
            batch_size != 1
            or parallel_paths != 1
            or self.self_speculative_decoding
            or batch.get("images") is not None
            or batch.get("tgt") is not None
        ):
            raise ValueError("This decoder supports ordinary single-sequence text generation")
        if getattr(self, "fp8_target_kv", False):
            if (
                batch_size != 1
                or parallel_paths != 1
                or batch.get("images") is not None
                or batch.get("tgt") is not None
                or decode_strategy.return_attention
                or int(batch["srclen"][0]) != batch["src"].size(1)
                or bool(batch["src"].eq(self._tgt_pad_idx).any())
            ):
                raise ValueError("FP8 KV requires unpadded single-sequence text generation without attention output")
            scratch = self.self_speculative_num_tokens if self.self_speculative_decoding else 0
            if batch["src"].size(1) + decode_strategy.max_length + scratch > self.model.decoder.kvcache_maxsize:
                raise ValueError("FP8 KV context must fit the prompt, output budget, and speculative scratch")

    def _prepare_sources(self, batch):
        """Return the source side the decoder prefills, unpadded when possible."""
        src = batch["src"]
        src_len = batch["srclen"]
        if batch["left_pad"]:
            return src, src_len, None
        # split src into src and target_prefix to avoid padding.
        return self.split_src_to_prevent_padding(src, src_len)

    def _initialize_strategy(self, decode_strategy, src, src_len, target_prefix, batch_size, parallel_paths):
        """Initialise the strategy and size the cache for the whole request."""
        fn_tile, src = decode_strategy.initialize(
            src,
            src_len,
            target_prefix=target_prefix,
        )
        prefill_length = max(src_len.tolist())
        looped = getattr(self.model.decoder, "uses_layer_loop", False) is True
        if looped:
            if (
                batch_size != 1
                or parallel_paths != 1
                or decode_strategy.return_attention
                or bool((src_len != src.size(1)).any())
            ):
                # A single sequence is never padded, and the pad id can be a real
                # token (Inkling pads with <|endoftext|>), so compare lengths.
                raise ValueError(
                    "Looped decoding requires one unpadded sequence without beam search or attention output"
                )
            capacity = prefill_length + decode_strategy.max_length
            if capacity > self.model.decoder.kvcache_maxsize:
                raise ValueError("Looped decoder context must fit the prompt and output budget")
            self.model.decoder._loop_cache_capacity = capacity
        if getattr(self.model.decoder, "extended_decode_cuda_graph", False):
            if prefill_length + decode_strategy.max_length > self.model.decoder.kvcache_maxsize:
                raise ValueError("Extended graph context must fit the prompt and output budget")
        return fn_tile, src, prefill_length, looped

    def _decide_decoding_path(self, batch, decode_strategy, batch_size, parallel_paths, looped):
        """Pick the speculative, fast-greedy or graph path for this batch."""
        dspark = getattr(self, "dspark", None)
        block_drafter = dspark or getattr(self, "dflash2", None)
        use_spec_decoding = self._speculative_eligible(batch, decode_strategy, batch_size, dspark, block_drafter)
        if dspark is not None and not use_spec_decoding:
            raise ValueError(
                "DSpark requires one unpadded sequence, greedy decoding, and no presence or frequency penalty"
            )
        if getattr(self, "dflash2", None) is not None:
            if not (self.top_k == 1 or self.temperature == 0):
                raise ValueError("DFlash2 supports greedy decoding only (top_k=1 or temperature=0)")
            if not use_spec_decoding:
                raise ValueError(
                    "DFlash2 requires batch_size=1, beam_size=1, n_best=1, min_length=0, "
                    "text-only inputs, no attention output, no target prefix, and no decode constraints; "
                    "disable dflash2_model to use normal decoding for this request"
                )
        # Use the effective strategy, including speculative-config fallbacks.
        self.model.decoder._decode_graph_request_allowed = (
            parallel_paths == 1
            and not use_spec_decoding
            and not decode_strategy.return_attention
            and (looped or batch.get("images") is None)
        )
        self.model.decoder._verify_graph_request_allowed = use_spec_decoding
        if self.self_speculative_decoding and not use_spec_decoding:
            self._log(
                "self_speculative_decoding requires one sequence, one hypothesis, greedy or sampled selection, "
                "no decode constraints, text-only inputs, no attention output, "
                "and a model with loaded MTP heads; using normal decoding"
            )

        fast_greedy = self._fast_greedy_eligible(decode_strategy, batch_size, parallel_paths, use_spec_decoding)
        graph_greedy = (
            getattr(self, "extended_greedy_cuda_graph", True)
            and getattr(self.model.decoder, "extended_decode_cuda_graph", False)
            and not self.global_scorer.has_cov_pen
            and fast_greedy
        )
        if looped and fast_greedy:
            decode_strategy.enable_fast_greedy()

        full_chunk_only = getattr(self.model.decoder, "_full_chunk_verifier", False) is True
        verify_len = 0
        if use_spec_decoding:
            qwen_recurrent_mtp = (
                block_drafter is not None or getattr(self.model.mtp_heads[0], "emb_norm", None) is not None
            )
            draft_count = self.self_speculative_num_tokens if qwen_recurrent_mtp else len(self.model.mtp_heads)
            verify_len = draft_count + 1 if full_chunk_only else min(draft_count + 1, self.max_length)
            self.model.decoder._verify_graph_sequence_length = verify_len

        return _DecodingPlan(
            speculative=use_spec_decoding,
            graph_greedy=graph_greedy,
            full_chunk_only=full_chunk_only,
            verify_len=verify_len,
            dspark=dspark,
            block_drafter=block_drafter,
        )

    def _speculative_eligible(self, batch, decode_strategy, batch_size, dspark, block_drafter):
        """Return True when this request can verify a draft chunk in one pass."""
        if not self.self_speculative_decoding:
            return False
        if not isinstance(decode_strategy, GreedySearchLM):
            return False
        if self.beam_size != 1 or self.n_best != 1 or batch_size != 1:
            return False
        if self.min_length != 0 or self.ban_unk_token or self.block_ngram_repeat != 0:
            return False
        if decode_strategy.return_attention or decode_strategy.target_prefix is not None:
            return False
        if dspark is not None:
            if self.presence_penalty or self.frequency_penalty:
                return False
            if not (self.top_k == 1 or self.temperature == 0):
                return False
        elif batch.get("images") is not None:
            return False
        return block_drafter is not None or len(getattr(self.model, "mtp_heads", [])) > 0

    def _fast_greedy_eligible(self, decode_strategy, batch_size, parallel_paths, use_spec_decoding):
        """Return True when the looped decoder can take its fast greedy path.

        Verification chunks are appended with ``advance_speculative``, which does
        not write the fast-greedy history buffer; the tail step would rebuild
        ``alive_seq`` from that stale buffer and drop the accepted tokens.
        """
        if not isinstance(decode_strategy, GreedySearchLM):
            return False
        if use_spec_decoding:
            return False
        if batch_size != 1 or parallel_paths != 1 or getattr(self, "parallel_gpu", 1) != 1:
            return False
        if self.n_best != 1 or not (self.top_k == 1 or self.temperature == 0):
            return False
        if decode_strategy.return_attention or decode_strategy.target_prefix is not None:
            return False
        return not (
            getattr(decode_strategy, "presence_penalty", True)
            or getattr(decode_strategy, "frequency_penalty", True)
            or getattr(decode_strategy, "min_length", True)
            or getattr(decode_strategy, "ban_unk_token", True)
            or getattr(decode_strategy, "block_ngram_repeat", True)
        )

    def _warmup_required(self, looped):
        """Return True when the compile warmup has to run before decoding."""
        return (
            EOLE_TORCH_COMPILE
            and not looped
            and not getattr(self.model.decoder, "has_extended_cache", False)
            and getattr(self.model.decoder, "residual_mixer", None) is None
        )

    def _warmup_decoder(self, batch, decode_strategy, src, src_len, fn_tile, plan):
        """Build the decode graph on the real batch before the measured steps."""
        # use the current batch to generate the decode graph (B, 1)
        # we need proper set up to run the forward pass of the decoder or decoder layer
        start_wu = time()
        images = batch.get("images", None)
        if images is not None:
            emb, _ = self.model.embed_vision_language_features(src, images=images)
        else:
            emb = self.model.tgt_emb(src, step=0)
        tgt_pad_mask = src.eq(self._tgt_pad_idx).unsqueeze(1)  # [B, 1, T_tgt]
        self.model.decoder._init_cache(emb, tgt_pad_mask)
        self.model.decoder.map_state(fn_tile)
        self._warmup_compile_modes(emb, tgt_pad_mask, decode_strategy)
        if self._speculative_warmup_required(plan):
            self._warmup_speculative_decoder(emb, plan.verify_len)
        if images is None:
            # Prepare the verifier before prefill creates prompt-sized
            # activations that would otherwise enter its cache identity.
            self._warmup_prefill(
                src,
                src_len,
                speculative=plan.speculative,
                decode_strategy=decode_strategy,
                fn_tile=fn_tile,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.warmup_time.append(time() - start_wu)
        self._log(f"Warmup lasted: {time() - start_wu:.1f} sec")

    def _warmup_compile_modes(self, emb, tgt_pad_mask, decode_strategy):
        """Compile the decode graph, or the first layer when replay is unavailable."""
        replay_options = {"tgt_pad_mask": tgt_pad_mask, "return_attn": decode_strategy.return_attention}
        if EOLE_COMPILE_MODE in ["0", "1"]:
            self.model.decoder._compile_decoder(
                emb=emb, tgt_pad_mask=tgt_pad_mask, return_attn=decode_strategy.return_attention
            )
        elif EOLE_COMPILE_MODE == "2" and self.model.decoder._can_replay_decoder(emb, replay_options, for_warmup=True):
            self.model.decoder._compile_decoder(
                emb=emb, tgt_pad_mask=tgt_pad_mask, return_attn=decode_strategy.return_attention
            )
        elif EOLE_COMPILE_MODE in ["2", "3"] and not self.model.decoder._can_replay_decoder(
            emb, replay_options, for_warmup=True
        ):
            self.model.decoder.transformer_layers[0]._compile_decoder(
                emb,
                position_embeddings=self._warmup_position_embeddings(emb),
                cache_seqlens=self.model.decoder.cache_seqlens,
            )

    def _speculative_warmup_required(self, plan):
        """Return True when the verifier shapes have to be prepared as well."""
        return (
            plan.speculative
            and self.max_length > 1
            and EOLE_COMPILE_MODE in ("0", "1", "2")
            and (not plan.full_chunk_only or self.max_length >= plan.verify_len)
        )

    def _decode_loop(self, state):
        """Run decode steps until the strategy asks to stop."""
        decode_strategy = state.decode_strategy
        if self.report_time:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            state.beg_time = time()
        self._init_decode_counters(state.plan)
        if state.plan.speculative:
            # Keep the single batch row stable while a verification chunk
            # is temporarily longer than a normal decode step.
            decode_strategy.static_batch_size = True
        while state.step < decode_strategy.max_length:
            if state.streamer is not None and getattr(state.streamer, "cancelled", False):
                from eole.predict.streamer import GenerationCancelled

                raise GenerationCancelled()
            if state.plan.speculative and state.pending_spec is not None:
                self._speculative_round(state)
                if self._any_finished(decode_strategy):
                    decode_strategy.update_finished()
                    if decode_strategy.done:
                        break
                continue
            if self._decode_step(state):
                break

        if self.report_time and state.decode_start is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._record_decode_timing(decode_strategy.predictions, perf_counter() - state.decode_start)

        self._log_draft_acceptance(state.plan)

        if state.plan.speculative and hasattr(self.model, "clear_mtp_cache"):
            self.model.clear_mtp_cache()

        if getattr(self, "dflash2", None) is not None:
            self.dflash2.reset()
            self._dflash2_features = None
        if state.plan.dspark is not None:
            state.plan.dspark.reset()
            self._dspark_features = None
        self.model.decoder._disable_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if state.streamer is not None:
            state.streamer.end()

    def _init_decode_counters(self, plan):
        """Reset the draft-acceptance counters and the profiling events."""
        self._speculative_drafted_tokens = 0
        self._speculative_accepted_tokens = 0
        self._speculative_drafted_by_position = [0] * self.self_speculative_num_tokens
        self._speculative_accepted_by_position = [0] * self.self_speculative_num_tokens
        self._mtp_profile_enabled = plan.speculative and self.report_time and torch.cuda.is_available()
        self._mtp_profile_events = {
            name: []
            for name in (
                "draft",
                "mtp_head",
                "draft_vocab",
                "verify",
                "verify_decoder",
                "verify_vocab",
                "state_commit",
            )
        }

    @staticmethod
    def _any_finished(decode_strategy):
        """Return True when any live path has emitted its end of sequence."""
        return any([any(sublist) for sublist in decode_strategy.is_finished_list])

    def _decode_step(self, state):
        """Run one ordinary decode step; return True when decoding is finished."""
        decode_strategy = state.decode_strategy
        decoder_input = state.src if state.step == 0 else decode_strategy.current_predictions.view(-1, 1)
        cur_position = state.step if state.step == 0 else state.step + state.prefill_length - 1
        graph_kwargs = {"graph_greedy": True} if state.plan.graph_greedy and state.step > 0 else {}
        decoded = self._decode_and_generate(
            decoder_input,
            None,
            src_len=decode_strategy.src_len,
            step=cur_position,
            images=state.batch.get("images", None) if state.step == 0 else None,
            return_hidden=state.plan.speculative,
            return_all_hidden=state.plan.speculative and state.step == 0,
            **graph_kwargs,
        )
        log_probs, attn = self._take_decoded(state, decoded, decoder_input, cur_position)

        if state.step == 0:
            log_probs = self.tile_to_beam_size_after_initial_step(state.fn_tile, log_probs)

        selected_token = None
        if isinstance(log_probs, tuple):
            # The graphed decoder already selected the token on device and
            # returns (ids, scores) instead of host log probabilities.
            selected_token = decode_strategy.advance_greedy_selection(*log_probs)
        else:
            decode_strategy.advance(log_probs, attn)
        state.step += 1
        if self.report_time and state.step == 1:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.step0_time.append(time() - state.beg_time)
            state.decode_start = perf_counter()
        any_finished = self._any_finished(decode_strategy)

        if state.streamer is not None:
            state.streamer.put(decode_strategy.current_predictions[:1] if selected_token is None else [selected_token])

        if any_finished:
            decode_strategy.update_finished()
            if decode_strategy.done:
                return True

        if state.plan.speculative and state.step < decode_strategy.max_length:
            self._speculative_round(state)
            any_finished = self._any_finished(decode_strategy)
            if any_finished:
                decode_strategy.update_finished()
                if decode_strategy.done:
                    return True

        if state.parallel_paths > 1 or (any_finished and not decode_strategy.static_batch_size):
            self.model.decoder.map_state(lambda state: state[decode_strategy.select_indices])

        if not (state.plan.speculative and state.pending_spec is not None):
            # The speculative verifier has already reserved capacity
            # for its entire chunk; no normal one-token growth check
            # is needed before the next speculative step.
            self.model.decoder._extend_cache()
        return False

    def _take_decoded(self, state, decoded, decoder_input, cur_position):
        """Unpack one forward pass and remember the hidden state a drafter needs."""
        if not state.plan.speculative:
            log_probs, attn = decoded
            return log_probs, attn
        if state.step == 0:
            log_probs, attn, hidden, all_hidden = decoded
            self._prime_drafter(state, all_hidden, decoder_input)
            state.hidden_position = state.prefill_length - 1
        else:
            log_probs, attn, hidden = decoded
            state.hidden_position = cur_position
        state.hidden = hidden
        return log_probs, attn

    def _prime_drafter(self, state, all_hidden, decoder_input):
        """Hand the prefill hidden states to whichever drafter this run uses."""
        dspark = state.plan.dspark
        if dspark is not None:
            dspark.reset()
            dspark.set_context(self._dspark_features, 0)
        elif getattr(self, "dflash2", None) is not None:
            self.dflash2.reset()
            self.dflash2.set_context(self._dflash2_features, state.prefill_length - self._dflash2_features.size(1))
        elif getattr(self.model.mtp_heads[0], "emb_norm", None) is not None:
            self.model.init_mtp_cache(all_hidden, decoder_input, self.max_length)

    _trace_speculation = False

    def _speculation_range(self, phase):
        if self._trace_speculation:
            return torch.cuda.nvtx.range(f"eole.speculation.{phase}")
        return nullcontext()

    def _speculative_round(self, state):
        """Draft, verify and commit one chunk, then queue the next draft context."""
        if state.pending_spec is not None:
            hidden, hidden_position = state.pending_spec
        else:
            hidden, hidden_position = state.hidden, state.hidden_position
        with self._speculation_range("round"):
            state.step, next_hidden, next_position = self._speculative_draft_verify(
                state.decode_strategy, hidden, hidden_position, state.step, state.streamer
            )
            state.pending_spec = (next_hidden, next_position)

    def _log_draft_acceptance(self, plan):
        """Log how many drafted tokens the verifier accepted."""
        if not (plan.speculative and self._speculative_drafted_tokens):
            return
        dspark = plan.dspark
        method = "DSpark" if dspark is not None else "DFlash2" if self.dflash2 is not None else "MTP"
        accepted_rate = self._speculative_accepted_tokens / self._speculative_drafted_tokens
        self._log(
            f"{method} draft acceptance: "
            + f"{self._speculative_accepted_tokens}/{self._speculative_drafted_tokens} tokens "
            f"({accepted_rate:.1%})"
        )
        position_rates = [
            f"p{index + 1}={accepted / drafted:.1%}"
            for index, (accepted, drafted) in enumerate(
                zip(self._speculative_accepted_by_position, self._speculative_drafted_by_position)
            )
            if drafted
        ]
        self._log(f"{method} acceptance by draft position: " + ", ".join(position_rates))
        state = getattr(dspark, "_graph_state", None)
        if state is not None:
            self._log(f"DSpark drafter CUDA graph captured={state.graph.graph is not None}")
        if dspark is not None and self.model.decoder.loop_verifier_graph_supported:
            graph = self.model.decoder._verify_graph
            self._log(f"DSpark verifier CUDA graph captured={graph is not None and graph.graph is not None}")
        if self._mtp_profile_enabled:
            torch.cuda.synchronize()
            phase_ms = {
                name: sum(start.elapsed_time(end) for start, end in events)
                for name, events in self._mtp_profile_events.items()
            }
            self._log(
                f"{'DSpark' if dspark is not None else 'MTP'} phase time (GPU ms): "
                f"draft={phase_ms['draft']:.1f}, verify={phase_ms['verify']:.1f}, "
                f"mtp_head={phase_ms['mtp_head']:.1f}, draft_vocab={phase_ms['draft_vocab']:.1f}, "
                f"verify_decoder={phase_ms['verify_decoder']:.1f}, "
                f"verify_vocab={phase_ms['verify_vocab']:.1f}, "
                f"state_commit={phase_ms['state_commit']:.1f}, "
                f"cycles={len(self._mtp_profile_events['draft'])}"
            )

    def _estimate(self, src, decode_strategy, batch_size, parallel_paths):
        """Run the estimator head over the decoded sequences, or return neutral values."""
        if not self.add_estimator:
            return [[1.0 for _ in range(self.beam_size)] for _ in range(batch_size)]
        if not self.estim_only:
            dec_in, parallel_paths = self._estimator_inputs(src, decode_strategy, parallel_paths)
        else:
            dec_in = src
            parallel_paths = 1
        tgt_pad_mask = dec_in.eq(self._tgt_pad_idx).unsqueeze(1)  # [B, T_tgt]
        emb = self.model.tgt_emb(dec_in)
        self.model.decoder._disable_cache()
        dec_out, _ = self.model.decoder(
            emb,
            enc_out=None,
            return_attn=False,
            tgt_pad_mask=tgt_pad_mask,
        )
        in_estim = self._pool_estimator_input(dec_out, dec_in)
        estim = self.model.estimator(in_estim.to(dec_out.dtype)).squeeze(-1)
        return [[estim[i].item() for i in range(j, j + parallel_paths)] for j in range(0, len(estim), parallel_paths)]

    def _estimator_inputs(self, src, decode_strategy, parallel_paths):
        """Return the token ids the estimator consumes, and the paths they cover."""
        dec_in = [item for sublist in decode_strategy.predictions for item in sublist]
        src = tile(src, parallel_paths)
        concat_seq = [torch.cat((s, d), dim=0) for s, d in zip(src, dec_in)]
        # make padding left sided
        concat_seq = [x.flip(dims=[0]) for x in concat_seq]
        concat_seq = pad_sequence(concat_seq, batch_first=True, padding_value=self._tgt_pad_idx)
        concat_seq = concat_seq.flip(dims=[1])
        # remove eos
        return concat_seq[:, :-1], parallel_paths

    def _pool_estimator_input(self, dec_out, dec_in):
        """Pool the decoder output the way the configured estimator expects."""
        if self.estimator_type == "average":
            pad_mask = ~dec_in.eq(self._tgt_pad_idx)
            in_estim = (dec_out * pad_mask.unsqueeze(-1).float()).sum(dim=1) / pad_mask.sum(dim=1, keepdim=True).float()
            return in_estim
        if self.estimator_type == "last_token":
            return dec_out[:, -1, :]
        raise ValueError("Decoder only model should use average or last token estimator")

    def _speculative_draft_verify(self, decode_strategy, hidden, hidden_position, step, streamer=None):
        """Draft with MTP heads and verify the chunk in one main-model pass."""
        seed = decode_strategy.current_predictions.view(-1, 1)
        remaining = decode_strategy.max_length - step
        if remaining <= 1:
            return self._verify_last_token(decode_strategy, seed, hidden_position, step, streamer)

        dspark = getattr(self, "dspark", None)
        block_drafter = dspark or getattr(self, "dflash2", None)
        with self._speculation_range("draft"):
            drafts = self._draft_chunk(block_drafter, hidden, seed, hidden_position, remaining)
        num_draft = min(len(drafts), remaining - 1)
        if num_draft == 0:
            return step, hidden, hidden_position
        drafts = drafts[:num_draft]
        draft_tensor = torch.cat(drafts, dim=1)
        verify_input = torch.cat([seed, draft_tensor], dim=1)

        with self._speculation_range("verify"):
            verify_log_probs, verify_hidden, linear_layers = self._verify_chunk(
                verify_input, decode_strategy, hidden_position, dspark, block_drafter
            )
        predicted = self._select_target_tokens(verify_log_probs, draft_tensor, decode_strategy)
        fast_chunk_advance = decode_strategy.target_prefix is None
        accepted, advance_count, finished = self._accepted_prefix(
            predicted, drafts, draft_tensor, num_draft, fast_chunk_advance, decode_strategy
        )
        self._count_drafts(num_draft, accepted)
        with self._speculation_range("commit"):
            self._commit_verification(
                dspark, block_drafter, linear_layers, accepted, advance_count, fast_chunk_advance, verify_input
            )
        step, last_advanced = self._advance_verification(
            decode_strategy,
            predicted,
            verify_log_probs,
            step,
            advance_count,
            accepted,
            finished,
            fast_chunk_advance,
            streamer,
        )
        self._set_draft_context(verify_hidden, predicted, last_advanced, hidden_position, dspark)

        # The verifier's hidden at `last_advanced` produced the current token,
        # so it is the correct context for drafting the next chunk.
        return (
            step,
            verify_hidden[:, last_advanced : last_advanced + 1, :],
            hidden_position + 1 + last_advanced,
        )

    def _verify_last_token(self, decode_strategy, seed, hidden_position, step, streamer):
        """Decode the final token without drafting: no later chunk reserves cache."""
        # Speculative iterations skip the normal end-of-step cache growth;
        # reserve this last token explicitly when no further verifier will
        # run to reserve capacity for us.
        if hasattr(self.model.decoder, "_extend_cache"):
            self.model.decoder._extend_cache(threshold=1, addzeros=32)
        log_probs, _, next_hidden = self._decode_and_generate(
            seed,
            None,
            src_len=decode_strategy.src_len,
            step=hidden_position + 1,
            return_hidden=True,
            profile_events=self._mtp_profile_events if self._mtp_profile_enabled else None,
        )
        decode_strategy.advance(log_probs, None)
        if streamer is not None:
            streamer.put(decode_strategy.current_predictions[:1])
        return step + 1, next_hidden[:, -1:, :], hidden_position + 1

    def _draft_chunk(self, block_drafter, hidden, seed, hidden_position, remaining):
        """Propose the next chunk of tokens with the configured drafter."""
        draft_events = None
        if self._mtp_profile_enabled:
            draft_events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            draft_events[0].record()
        if block_drafter is not None:
            drafts = block_drafter.draft(
                self.model, seed, hidden_position + 1, min(self.self_speculative_num_tokens, remaining - 1)
            )
        else:
            drafts = self.model.draft_mtp_tokens(
                hidden,
                seed,
                hidden_position,
                max_tokens=min(self.self_speculative_num_tokens, remaining - 1),
                profile_events=self._mtp_profile_events if self._mtp_profile_enabled else None,
            )
        if draft_events is not None:
            draft_events[1].record()
            self._mtp_profile_events["draft"].append(draft_events)
        return drafts

    def _verify_chunk(self, verify_input, decode_strategy, hidden_position, dspark, block_drafter):
        """Run one forward pass over seed plus drafts, restoring state on failure."""
        # Eager decoding grows its KV cache on demand. The ordinary decode
        # loop extends it after each forward, but speculative verification
        # consumes several positions in one forward and runs before that
        # extension point. Reserve the entire chunk first; otherwise
        # flash_attn_with_kvcache can write past the dynamic cache allocation
        # when compilation is disabled.
        if hasattr(self.model.decoder, "_extend_cache"):
            self.model.decoder._extend_cache(threshold=verify_input.size(1), addzeros=max(32, verify_input.size(1)))

        linear_layers = [
            module
            for module in self.model.decoder.modules()
            if isinstance(module, GatedDeltaNet)
            and module.conv_state is not None
            and module.recurrent_state is not None
        ]
        for layer in linear_layers:
            layer.begin_speculation(verify_input.size(1))
        if dspark is not None:
            self.model.decoder.begin_loop_verification()
        self.model.decoder._speculative_forward = True
        verify_events = None
        if self._mtp_profile_enabled:
            verify_events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            verify_events[0].record()
        try:
            verify_log_probs, _, verify_hidden = self._decode_and_generate(
                verify_input,
                None,
                src_len=decode_strategy.src_len,
                step=hidden_position + 1,
                return_hidden=True,
                profile_events=self._mtp_profile_events if self._mtp_profile_enabled else None,
            )
            if verify_events is not None:
                verify_events[1].record()
                self._mtp_profile_events["verify"].append(verify_events)
        except Exception:
            for layer in linear_layers:
                layer.discard_speculation()
            if dspark is not None:
                self.model.decoder.finish_loop_verification(0)
            if block_drafter is None:
                self.model.commit_mtp_draft(0)
            raise
        finally:
            self.model.decoder._speculative_forward = False
            for layer in linear_layers:
                layer.end_speculation()
        return verify_log_probs, verify_hidden, linear_layers

    def _select_target_tokens(self, verify_log_probs, draft_tensor, decode_strategy):
        """Pick the target's token for every verified position."""
        presence_penalty = getattr(decode_strategy, "presence_penalty", 0.0)
        frequency_penalty = getattr(decode_strategy, "frequency_penalty", 0.0)
        if (self.top_k == 1 or self.temperature == 0.0) and not presence_penalty and not frequency_penalty:
            # Like max(dim=-1) in ordinary decoding, argmax chooses the first tied token.
            predicted = verify_log_probs.argmax(dim=-1)
        else:
            from eole.predict.speculative_sampling import sample_target_chunk

            predicted = sample_target_chunk(
                verify_log_probs,
                draft_tensor,
                decode_strategy.alive_seq[:, 1:],
                self.temperature,
                self.top_k,
                self.top_p,
                presence_penalty,
                frequency_penalty,
            )
        broadcast_from_rank_zero(predicted, getattr(self, "parallel_gpu", 1))
        return predicted

    def _accepted_prefix(self, predicted, drafts, draft_tensor, num_draft, fast_chunk_advance, decode_strategy):
        """Return the accepted draft count, tokens to advance, and EOS flag."""
        if not fast_chunk_advance:
            accepted = 0
            while accepted < num_draft and torch.equal(predicted[:, accepted], drafts[accepted].squeeze(1)):
                accepted += 1
            return accepted, 0, 0
        # Determine the accepted draft prefix and any EOS truncation on
        # device. A per-position torch.equal() loop synchronizes once for
        # every proposed token; transfer the three scalar decisions only
        # once for this batch-one greedy path.
        matches = predicted[:, :num_draft].eq(draft_tensor)
        mismatches = ~matches
        first_mismatch = mismatches.to(torch.int32).argmax(dim=1)
        accepted_tensor = torch.where(mismatches.any(dim=1), first_mismatch, num_draft)
        candidate_count = accepted_tensor + 1  # accepted drafts plus target correction/bonus
        candidate_positions = torch.arange(predicted.size(1), device=predicted.device).unsqueeze(0)
        eos_hits = torch.isin(predicted, decode_strategy.eos_t)
        eos_hits = eos_hits & candidate_positions.lt(candidate_count.unsqueeze(1))
        has_eos = eos_hits.any(dim=1)
        first_eos = eos_hits.to(torch.int32).argmax(dim=1)
        count_tensor = torch.where(has_eos, first_eos + 1, candidate_count)
        accepted, advance_count, finished = map(
            int,
            torch.stack((accepted_tensor[0], count_tensor[0], has_eos[0].to(torch.int64))).tolist(),
        )
        return min(accepted, advance_count), advance_count, finished

    def _count_drafts(self, num_draft, accepted):
        """Record how many drafts were proposed and accepted, per position."""
        self._speculative_drafted_tokens += num_draft
        self._speculative_accepted_tokens += accepted
        for index in range(num_draft):
            self._speculative_drafted_by_position[index] += 1
            if index < accepted:
                self._speculative_accepted_by_position[index] += 1

    def _commit_verification(
        self, dspark, block_drafter, linear_layers, accepted, advance_count, fast_chunk_advance, verify_input
    ):
        """Commit the verified prefix to the caches and rewind the rest."""
        state_commit_events = None
        if self._mtp_profile_enabled:
            state_commit_events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            state_commit_events[0].record()
        committed_inputs = min(accepted + 1, advance_count) if fast_chunk_advance else accepted + 1
        if dspark is not None:
            self.model.decoder.finish_loop_verification(committed_inputs)
        if block_drafter is None:
            self.model.commit_mtp_draft(committed_inputs)

        # The verifier consumed seed plus all draft inputs. Commit only those
        # through the last accepted draft; attention cache writes after that
        # point are discarded by rewinding its position counter.
        GatedDeltaNet.commit_speculation_group(linear_layers, committed_inputs)
        rejected = verify_input.size(1) - committed_inputs
        if dspark is None and rejected and self.model.decoder.cache_seqlens is not None:
            self.model.decoder.cache_seqlens.sub_(rejected)
        if state_commit_events is not None:
            state_commit_events[1].record()
            self._mtp_profile_events["state_commit"].append(state_commit_events)
        return committed_inputs

    def _advance_verification(
        self,
        decode_strategy,
        predicted,
        verify_log_probs,
        step,
        advance_count,
        accepted,
        finished,
        fast_chunk_advance,
        streamer,
    ):
        """Advance the strategy over the verified tokens; return the last index used."""
        if not fast_chunk_advance:
            last_advanced = 0
            for index in range(accepted + 1):
                decode_strategy.advance(verify_log_probs[:, index, :], None)
                step += 1
                last_advanced = index
                if streamer is not None:
                    streamer.put(decode_strategy.current_predictions[:1])
                if any(any(done) for done in decode_strategy.is_finished_list):
                    break
            return step, last_advanced
        emitted = decode_strategy.advance_speculative(predicted, verify_log_probs, advance_count, finished)
        step += advance_count
        last_advanced = advance_count - 1
        if streamer is not None:
            for index in range(advance_count):
                streamer.put(emitted[:, index])
        return step, last_advanced

    def _set_draft_context(self, verify_hidden, predicted, last_advanced, hidden_position, dspark):
        """Keep the drafter's context in step with the committed tokens."""
        if dspark is not None:
            dspark.set_context(self._dspark_features[:, : last_advanced + 1], hidden_position + 1)
        elif getattr(self, "dflash2", None) is not None:
            self.dflash2.set_context(self._dflash2_features[:, : last_advanced + 1], hidden_position + 1)
        else:
            self.model.set_mtp_context(
                verify_hidden[:, : last_advanced + 1, :],
                predicted[:, : last_advanced + 1],
                hidden_position + 1,
            )

    def _score_target(self, batch, enc_out, src_len):
        src = batch["src"]
        src_len = batch["srclen"]
        tgt = batch["tgt"]

        log_probs, attn = self._decode_and_generate(
            src,
            None,
            src_len=src_len,
        )

        log_probs[:, :, self._tgt_pad_idx] = 0
        tgt = tgt.unsqueeze(2)
        gold_log_probs = log_probs.gather(2, tgt).squeeze(-1)
        gold_scores = gold_log_probs.sum(dim=1).view(-1)

        if self.return_gold_log_probs:
            return gold_scores, gold_log_probs

        return gold_scores, None
