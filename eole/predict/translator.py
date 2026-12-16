#!/usr/bin/env python
"""Translator Class and builder"""

import torch
from torch.nn.utils.rnn import pad_sequence
from eole.predict.decode_strategy import build_decode_strategy
from eole.utils.misc import tile, sequence_mask
from eole.utils.alignment import extract_alignment
from eole.predict.inference import Inference
from eole import EOLE_TORCH_COMPILE, EOLE_COMPILE_MODE
from time import time


class Translator(Inference):
    def _align_forward(self, batch, predictions):
        """
        For a batch of input and its prediction, return a list of batch predict
        alignment src indice Tensor in size ``(batch, n_best,)``.
        """

        # (0) add BOS and padding to tgt prediction
        if "tgt" in batch.keys() and self.gold_align:
            self._log("Computing alignments with gold target")
            batch_tgt_idxs = batch["tgt"].transpose(1, 2)
        else:
            batch_tgt_idxs = self._align_pad_prediction(predictions, bos=self._tgt_bos_idx, pad=self._tgt_pad_idx)

        tgt_mask = (
            batch_tgt_idxs.eq(self._tgt_pad_idx)
            | batch_tgt_idxs.eq(self._tgt_bos_idx)
            | torch.any(
                torch.stack([batch_tgt_idxs.eq(eos_idx) for eos_idx in self._tgt_eos_idx]),
                dim=0,
            )
        )

        n_best = batch_tgt_idxs.size(1)
        # (1) Encoder forward.
        src, enc_states, enc_out, src_len = self._run_encoder(batch)

        # (2) Repeat src objects `n_best` times.
        # We use batch_size x n_best, get ``(batch * n_best, src_len)``
        src = tile(src, n_best)
        if enc_states is not None:
            # Quick fix. Transformers return None as enc_states.
            # enc_states are only used later on to init decoder's state
            # but are never used in Transformer decoder, so we can skip
            enc_states = tile(enc_states, n_best)
        if isinstance(enc_out, tuple):
            enc_out = tuple(tile(x, n_best) for x in enc_out)
        else:
            enc_out = tile(enc_out, n_best)
        src_len = tile(src_len, n_best)  # ``(batch * n_best,)``

        # (3) Init decoder with n_best src,
        self.model.decoder.init_state(enc_out=enc_out, enc_states=enc_states)

        # (4) reshape and apply pad masking in the target sequence
        tgt = batch_tgt_idxs.view(-1, batch_tgt_idxs.size(-1))
        src_pad_mask = src.eq(self._src_pad_idx).unsqueeze(1)
        tgt_pad_mask = tgt[:, :-1].eq(self._tgt_pad_idx).unsqueeze(1)
        dec_in = tgt[:, :-1]
        _, attns = self.model.decoder(
            self.model.tgt_emb(dec_in),
            enc_out=enc_out,
            src_pad_mask=src_pad_mask,
            tgt_pad_mask=tgt_pad_mask,
            with_align=True,
        )

        alignment_attn = attns["align"]  # ``(B, tgt_len-1, src_len)``
        # masked_select
        align_tgt_mask = tgt_mask.view(-1, tgt_mask.size(-1))
        prediction_mask = align_tgt_mask[:, 1:]  # exclude bos to match pred
        # get aligned src id for each prediction's valid tgt tokens
        alignment = extract_alignment(alignment_attn, prediction_mask, src_len, n_best)
        return alignment

    def predict_batch(self, batch, attn_debug, streamer=None):
        """Translate a batch of sentences."""
        if self.max_length_ratio > 0:
            max_length = int(min(self.max_length, batch["src"].size(1) * self.max_length_ratio + 5))
        else:
            max_length = self.max_length
        with torch.no_grad():
            decode_strategy = build_decode_strategy(self, len(batch["srclen"]), max_length, attn_debug)
            return self._predict_batch_with_strategy(batch, decode_strategy)

    def _run_encoder(self, batch):
        src = batch["src"]
        src_len = batch["srclen"]
        batch_size = len(batch["srclen"])

        if self.model.src_emb is not None:
            emb = self.model.src_emb(src)
            pad_mask = src.eq(self._src_pad_idx).unsqueeze(1)  # [B, 1, T_src]
            enc_out, enc_final_hs = self.model.encoder(emb, pad_mask=pad_mask)
        else:
            enc_out, enc_final_hs = self.model.encoder(src)
            # Encoder output length may differ from input (e.g. conv downsampling)
            src_len = torch.full((batch_size,), enc_out.size(1), dtype=torch.long, device=enc_out.device)

        if src_len is None:
            assert not isinstance(enc_out, tuple), "Ensemble decoding only supported for text data"
            src_len = torch.Tensor(batch_size).type_as(enc_out).long().fill_(enc_out.size(1))
        return src, enc_final_hs, enc_out, src_len

    def _predict_batch_with_strategy(self, batch, decode_strategy):
        """Translate a batch of sentences step by step using cache.

        Args:
            batch: a batch of sentences, yield by data iterator.
            decode_strategy (DecodeStrategy): A decode strategy to use for
                generate translation step by step.

        Returns:
            results (dict): The translation results.
        """
        self._configure_decode_strategy(decode_strategy)
        # (0) Prep the components of the search.
        parallel_paths = decode_strategy.parallel_paths  # beam_size
        batch_size = len(batch["srclen"])

        # Teacher-forced scoring must never replay a previous request.
        self.model.decoder._decode_graph_request_allowed = False

        # (1) Run the encoder on the src.
        beg_time = None
        if self.report_time:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            beg_time = time()
        src, enc_final_hs, enc_out, src_len = self._run_encoder(batch)
        self.model.decoder.init_state(enc_out=enc_out, enc_final_hs=enc_final_hs)

        gold_score, gold_log_probs = self._gold_score(
            batch,
            enc_out,
            src_len,
            enc_final_hs,
            batch_size,
            src,
        )

        # (2) prep decode_strategy. Possibly repeat src objects.
        fn_tile, enc_out = self._init_translation_strategy(batch, decode_strategy, enc_out, src_len)

        self.model.decoder._decode_graph_request_allowed = (
            self.decode_cuda_graph
            and self.data_type == "audio"
            and parallel_paths == 1
            and not decode_strategy.return_attention
            and not self.global_scorer.has_cov_pen
            and not self.top_k
            and not self.top_p
        )

        # (3) Begin decoding step by step:
        # save the initial encoder out for later estimator
        enc_out2, src_len2 = enc_out, src_len
        if self.add_estimator:
            enc_out2, src_len2 = self._snapshot_encoder_out(enc_out, decode_strategy)

        if self.report_time:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.step0_time.append(time() - beg_time)

        # (4) warmup for Torch compile
        if EOLE_TORCH_COMPILE:
            self._warmup_compile_translation(decode_strategy, enc_out, fn_tile)

        # (5) We start the Decoding loop
        self._log_inference_backends()
        self._decode_loop(decode_strategy, enc_out, parallel_paths)
        self._release_decode_cache()

        estim = self._estimate(src, decode_strategy, enc_out2, src_len2, parallel_paths)

        return self.report_results(
            gold_score,
            gold_log_probs,
            batch,
            batch_size,
            decode_strategy,
            estim,
        )

    def _init_translation_strategy(self, batch, decode_strategy, enc_out, src_len):
        """Initialise the strategy on the encoder output and repeat its states."""
        target_prefix = batch["tgt"] if self.tgt_file_prefix else None
        fn_tile, enc_out = decode_strategy.initialize(enc_out, src_len, target_prefix=target_prefix)
        if fn_tile is not None:
            self.model.decoder.map_state(fn_tile)
        return fn_tile, enc_out

    @staticmethod
    def _snapshot_encoder_out(enc_out, decode_strategy):
        """Keep the pre-decoding encoder output for the estimator head."""
        if torch.is_tensor(enc_out):
            return enc_out.clone(), decode_strategy.src_len.clone()
        if isinstance(enc_out, tuple):
            return tuple(tensor.clone() for tensor in enc_out), tuple(
                tensor.clone() for tensor in decode_strategy.src_len
            )
        raise TypeError("enc_out must be either a tensor or a tuple of tensors")

    def _warmup_compile_translation(self, decode_strategy, enc_out, fn_tile):
        """Build the decode graph on the real batch before the measured steps."""
        # use the current batch to generate the decode graph (B, 1)
        # we need proper set up to run the forward pass of the decoder or decoder layer
        assert not isinstance(enc_out, tuple), "torch.compile does not work with Ensembles"
        # Skip the eager forward and duplicate KV projections once this
        # fixed audio shape has been compiled. Step zero initializes fresh KV.
        if self.data_type == "audio":
            program = self.model.decoder
            if EOLE_COMPILE_MODE in ("2", "3"):
                program = program.transformer_layers[0]
            if tuple(enc_out.shape[:2]) in program.compiled_shapes:
                return
        start_wu = time()
        self._log("Warmup started")
        decoder_input = decode_strategy.current_predictions.view(-1, 1)
        emb = self.model.tgt_emb(decoder_input)
        tgt_pad_mask = decoder_input.eq(self._tgt_pad_idx).unsqueeze(1)  # [B, 1, T_tgt]
        src_max_len = enc_out.size(1)
        src_pad_mask = None
        if self.data_type != "audio":
            src_pad_mask = sequence_mask(decode_strategy.src_len, src_max_len).unsqueeze(1)
        self.model.decoder._init_cache(emb, tgt_pad_mask, enc_out=enc_out)
        self.model.decoder._forward_eager(emb, enc_out=enc_out, src_pad_mask=src_pad_mask, tgt_pad_mask=tgt_pad_mask)
        if EOLE_COMPILE_MODE in ["0", "1"]:
            self.model.decoder._compile_decoder(emb, enc_out, src_pad_mask, tgt_pad_mask, fn_tile)
        elif EOLE_COMPILE_MODE in ["2", "3"]:
            self.model.decoder.transformer_layers[0]._compile_decoder(
                emb,
                enc_out,
                None if src_pad_mask is None else src_pad_mask.unsqueeze(1),
                position_embeddings=self._warmup_position_embeddings(emb),
                cache_seqlens=self.model.decoder.cache_seqlens,
            )
        self.warmup_time.append(time() - start_wu)
        self._log(f"Warmup lasted: {time() - start_wu:.1f} sec")

    def _decode_loop(self, decode_strategy, enc_out, parallel_paths):
        """Run decode steps until the strategy asks to stop."""
        for step in range(decode_strategy.max_length):
            decoder_input = decode_strategy.current_predictions.view(-1, 1)
            log_probs, attn = self._decode_and_generate(
                decoder_input,
                enc_out,
                src_len=decode_strategy.src_len,
                step=step,
                return_attn=decode_strategy.return_attention,
            )
            decode_strategy.advance(log_probs, attn)
            any_finished = any([any(sublist) for sublist in decode_strategy.is_finished_list])
            if any_finished:
                decode_strategy.update_finished()
                if decode_strategy.done:
                    break

            select_indices = decode_strategy.select_indices

            if any_finished and not decode_strategy.static_batch_size:
                # Reorder states.
                enc_out = self._reorder_encoder_out(enc_out, select_indices)

            if parallel_paths > 1 or (any_finished and not decode_strategy.static_batch_size):
                self.model.decoder.map_state(lambda state: state[select_indices])

            self.model.decoder._extend_cache()  # noop when dynamic_shapes is False

    @staticmethod
    def _reorder_encoder_out(enc_out, select_indices):
        """Keep the encoder states aligned with the paths still being decoded."""
        if isinstance(enc_out, tuple):
            return tuple(x[select_indices] for x in enc_out)
        return enc_out[select_indices]

    def _release_decode_cache(self):
        """Drop the decode cache of this request."""
        self.model.decoder._disable_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _estimate(self, src, decode_strategy, enc_out2, src_len2, parallel_paths):
        """Run the estimator head over the decoded sequences, or return neutral values."""
        if self.add_estimator:
            estim = self._run_estimator(src, decode_strategy, enc_out2, src_len2, parallel_paths)
        else:
            count = enc_out2.size(0) if torch.is_tensor(enc_out2) else enc_out2[0].size(0)
            estim = torch.ones([count])
        return [[estim[i].item() for i in range(j, j + self.beam_size)] for j in range(0, len(estim), self.beam_size)]

    def _run_estimator(self, src, decode_strategy, enc_out2, src_len2, parallel_paths):
        """Forward the decoded sequences and the saved encoder output to the estimator."""
        dec_in = [item for sublist in decode_strategy.predictions for item in sublist]

        # Prepare estimator input = decoder out of each pred with initial enc_out
        dec_in = pad_sequence(dec_in, batch_first=True, padding_value=self._tgt_pad_idx)
        prepend_value = torch.full(
            (dec_in.size(0), 1),
            self._tgt_bos_idx,
            dtype=dec_in.dtype,
            device=dec_in.device,
        )
        dec_in = torch.cat((prepend_value, dec_in), dim=1)
        src_pad_mask = src.eq(self._src_pad_idx).unsqueeze(1)  # [B, 1, T_src]
        src_pad_mask = tile(src_pad_mask, parallel_paths)
        tgt_pad_mask = dec_in[:, :-1].eq(self._tgt_pad_idx).unsqueeze(1)  # [B, 1, T_tgt]
        emb = self.model.tgt_emb(dec_in[:, :-1])
        self.model.decoder._disable_cache()
        dec_out, _ = self.model.decoder(
            emb,
            enc_out=enc_out2,
            src_len=src_len2,
            step=None,
            return_attn=False,
            src_pad_mask=src_pad_mask,
            tgt_pad_mask=tgt_pad_mask,
        )
        in_estim2 = self._pool_estimator_input(dec_out, dec_in)
        return self.model.estimator(in_estim2.to(dec_out.dtype)).squeeze(-1)

    def _pool_estimator_input(self, dec_out, dec_in):
        """Pool the decoder output the way the configured estimator expects."""
        if self.estimator_type == "average":
            pad_mask2 = ~dec_in[:, :-1].eq(self._tgt_pad_idx)
            in_estim2 = (dec_out * pad_mask2.unsqueeze(-1).float()).sum(dim=1) / pad_mask2.sum(
                dim=1, keepdim=True
            ).float()
            return in_estim2
        if self.estimator_type == "last_token":
            return dec_out[:, -1, :]
        raise ValueError("EncoderDecoder model should use average or last token estimator")

    def _score_target(self, batch, enc_out, src_len):
        tgt = batch["tgt"]
        tgt_in = tgt[:, :-1]

        log_probs, attn = self._decode_and_generate(
            tgt_in,
            enc_out,
            src_len=src_len,
        )

        log_probs[:, :, self._tgt_pad_idx] = 0
        gold = tgt[:, 1:].unsqueeze(-1)
        gold_scores = log_probs.gather(2, gold)
        gold_scores = gold_scores.sum(dim=1).view(-1)
        return gold_scores, None
