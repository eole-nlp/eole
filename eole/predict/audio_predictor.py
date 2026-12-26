"""AudioPredictor: Audio prediction with forced decoder IDs,
token suppression, and sequential timestamp-seeking for long audio."""

import itertools
import os
import zlib
from collections import deque
from contextlib import contextmanager
from time import time

import torch

from eole.inputters.audio_chunking import AudioChunk, merge_speech_chunks
from eole.inputters.audio_utils import MelSpectrogram, log_mel_spectrogram
from eole.inputters.audio_vad import build_speech_detector
from eole.predict.alignment.vad import trim_word_pauses
from eole.predict.alignment.whisper import align_words, text_tokens
from eole.predict.audio_settings import audio_defaults, audio_request, search_settings
from eole.predict.audio_timestamps import format_transcription, wants_words
from eole.predict.translator import Translator


class AudioPredictor(Translator):
    """Translator subclass for audio encoder-decoder models.

    Adds:
      * Token suppression (suppress_tokens from eole config)
      * Forced decoder prefix (SOT, language, task tokens)
      * Sequential timestamp-seeking: decodes audio windows using timestamp
        tokens to determine seek advancement.
      * Optional voice activity detection before feature extraction.
      * Segment and word timestamps, separately or together.
    """

    all_audio_frames_valid = True  # Whisper pads the waveform before feature extraction.

    def __init__(
        self,
        model,
        vocabs,
        config,
        model_config,
        device_id=0,
        global_scorer=None,
        report_score=True,
        logger=None,
        return_gold_log_probs=False,
        prepare_projections=True,
    ):
        super().__init__(
            model,
            vocabs,
            config,
            model_config,
            device_id=device_id,
            global_scorer=global_scorer,
            report_score=report_score,
            logger=logger,
            return_gold_log_probs=return_gold_log_probs,
            prepare_projections=prepare_projections,
        )

        encoder_cfg = model_config.encoder
        self.sample_rate = encoder_cfg.sample_rate
        self.chunk_length = encoder_cfg.chunk_length
        self.n_fft = encoder_cfg.n_fft
        self.hop_length = encoder_cfg.hop_length
        self.num_mel_bins = encoder_cfg.num_mel_bins
        self.timestamp_resolution = encoder_cfg.timestamp_resolution
        self.chunk_samples = self.chunk_length * self.sample_rate
        self.n_frames = self.chunk_samples // self.hop_length
        self._defaults = audio_defaults(config)
        self._vad_config = config.vad
        self._detect_speech = build_speech_detector(config.vad, self.sample_rate)

        # Mel transform lives on CPU; output is moved to device in the seeking loop
        self._mel_transform = MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.num_mel_bins,
            power=2.0,
            norm="slaney",
            mel_scale="slaney",
            f_max=self.sample_rate / 2.0,
        )

        if config.data_type != "audio":
            raise ValueError(
                f"AudioPredictor requires data_type='audio', got '{config.data_type}'. Check your model config."
            )

        self.suppress_tokens = getattr(model_config, "suppress_tokens", None) or []
        self.begin_suppress_tokens = getattr(model_config, "begin_suppress_tokens", None) or []
        self.no_timestamps_token_id = getattr(model_config, "no_timestamps_token_id", None)
        self.word_timestamp_heads = getattr(model_config, "word_timestamp_heads", None)
        self.median_filter_width = getattr(model_config, "median_filter_width", 7)

        self._tokenizer = None
        try:
            from tokenizers import Tokenizer

            model_path = config.get_model_path()
            tokenizer_path = os.path.join(model_path, "tokenizer.json")
            if os.path.exists(tokenizer_path):
                self._tokenizer = Tokenizer.from_file(tokenizer_path)
        except ImportError:
            pass

        self._sot_id = self._tgt_start_with
        self._startofprev_id = self._tgt_vocab.lookup_token("<|startofprev|>")
        self.update_settings()

        unk_id = self._tgt_vocab.lookup_token("<unk>")
        # large-v3+ renamed <|nocaptions|> to <|nospeech|>
        self._no_speech_token_id = self._tgt_vocab.lookup_token("<|nospeech|>")
        if self._no_speech_token_id == unk_id:
            self._no_speech_token_id = self._tgt_vocab.lookup_token("<|nocaptions|>")
        if self._no_speech_token_id == unk_id:
            self._no_speech_token_id = None
            self._log(
                "No-speech token (<|nospeech|> or <|nocaptions|>) not found in vocabulary. "
                "No-speech probability tracking will be disabled."
            )
        self._no_speech_prob = 0.0
        self._no_speech_threshold = getattr(config, "no_speech_threshold", 0.6)

        self._fallback_temperatures = getattr(config, "fallback_temperatures", [0.0])
        self._compression_ratio_threshold = getattr(config, "compression_ratio_threshold", 2.4)
        self._logprob_threshold = getattr(config, "logprob_threshold", -1.0)
        self._seed = getattr(config, "seed", -1)

        # src dim 1 is mel bins not sequence length, so ratio is meaningless.
        self.max_length_ratio = 0

        if config.batch_size > 1 and not self._can_batch_audio():
            self._log(
                "Decoding files sequentially. Audio batching requires condition_on_previous_text=False, "
                "no word timestamps and a single fallback temperature (e.g. [0.0])."
            )

    def update_settings(self, **kwargs):
        request = audio_request(self._defaults, kwargs, self._vad_config)
        if wants_words(request.timestamps) and not self.word_timestamp_heads:
            raise ValueError("Word-level timestamps require word_timestamp_heads in the Whisper model config.")
        # Validate the entire prefix before changing the request or its caption metadata.
        prompt = request.initial_prompt
        sot = [self._sot_id]
        for key, value in (("Language", request.language), ("Task", request.task)):
            if value:
                token = f"<|{value}|>"
                token_id = self._tgt_vocab.lookup_token(token)
                if token_id == self._tgt_vocab.lookup_token("<unk>"):
                    raise ValueError(f"{key} token {token} not found in vocabulary.")
                sot.append(token_id)
        if request.vad_mode == "segment":
            if self.no_timestamps_token_id is None:
                raise ValueError("Whisper vad_mode='segment' requires no_timestamps_token_id.")
            sot.append(self.no_timestamps_token_id)
        if prompt and self._tokenizer is None:
            raise ValueError("initial_prompt requires a tokenizer.json in the model directory.")
        prompt_ids = self._tokenizer.encode(prompt).ids if prompt else []
        # Reserve at most half the context for previous text, including <|startofprev|>.
        prompt_budget = min(request.max_length // 2, request.max_length - len(sot))
        max_prompt = max(0, prompt_budget - 1)
        if request.condition_on_previous_text:
            prompt_ids = prompt_ids[-max_prompt:] if max_prompt else []
        prefix = [self._startofprev_id, *prompt_ids, *sot] if prompt_ids else sot
        self._validate_length(request.max_length, len(prefix))
        super().update_settings(**search_settings(request, self._tgt_vocab))
        self.language, self.audio_task = request.language, request.task
        self.condition_on_previous_text = request.condition_on_previous_text
        self.vad_mode = request.vad_mode
        self.timestamps_output = request.timestamps
        self._max_prompt_length = max_prompt
        self._initial_prompt_tokens = prompt_ids
        self._sot_sequence = sot
        self._decoder_prefix_ids = prefix
        self._tgt_start_with = prefix[0]

    def _can_batch_audio(self):
        return (
            not self.condition_on_previous_text
            and not wants_words(self.timestamps_output)
            and len(self._fallback_temperatures) <= 1
        )

    def _validate_length(self, max_length, prefix_length):
        # Each step consumes one decoder position, including the forced
        # prefix after the start token. Do not count the prefix twice.
        capacity = getattr(self.model.decoder, "kvcache_maxsize", None)
        if capacity is not None and max_length > capacity:
            raise ValueError(
                f"Whisper max_length ({max_length}) exceeds decoder capacity ({capacity}). "
                "Reduce max_length or increase context_length within the learned position limit."
            )
        if prefix_length > max_length:
            raise ValueError(
                f"Whisper prefix length ({prefix_length}) leaves no room for generation with max_length={max_length}."
            )

    def predict_batch(self, batch, attn_debug, streamer=None):
        """Override to inject decoder prefix tensor into batch."""
        prefix_length = batch["tgt"].size(1) if "tgt" in batch else len(self._decoder_prefix_ids)
        self._validate_length(self.max_length, prefix_length)
        if "tgt" not in batch and len(self._decoder_prefix_ids) > 1:
            device = batch["src"].device
            batch_size = len(batch["srclen"])
            batch["tgt"] = torch.tensor(
                [self._decoder_prefix_ids] * batch_size,
                dtype=torch.long,
                device=device,
            )
        self.tgt_file_prefix = "tgt" in batch
        if batch["src"].is_cuda:
            # Limit the Flash SDPA backend change to audio inference.
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                return Translator.predict_batch(self, batch, attn_debug, streamer)
        return Translator.predict_batch(self, batch, attn_debug, streamer)

    @staticmethod
    def _compression_ratio(text: str) -> float:
        """Gzip compression ratio — high values indicate repetitive text."""
        text_bytes = text.encode("utf-8")
        if len(text_bytes) == 0:
            return 0.0
        return len(text_bytes) / len(zlib.compress(text_bytes))

    @contextmanager
    def _search_params(self, **overrides):
        """Temporarily override search parameters for predict_batch."""
        saved = {k: getattr(self, k) for k in overrides}
        for k, v in overrides.items():
            setattr(self, k, v)
        try:
            yield
        finally:
            for k, v in saved.items():
                setattr(self, k, v)

    def _extract_result(self, results, row=0):
        """Extract decoded tokens, score, and logprob stats from predict_batch output."""
        token_ids = results["predictions"][row][0].tolist()
        prefix_strip = len(self._decoder_prefix_ids) - 1
        token_ids = token_ids[prefix_strip:]
        raw_score = results["scores"][row][0]
        score = float(raw_score) if hasattr(raw_score, "item") else raw_score
        n_tok = results["n_text_tokens"][row][0]
        return token_ids, score, n_tok

    def _decode_with_fallback(self, batch):
        """Decode with temperature fallback on repetitive/low-confidence output.

        Tries beam search first (temperature 0), then sampling at increasing
        temperatures. Accepts the first result that passes compression ratio
        and avg logprob checks, or the last attempt.

        Returns:
            (token_ids, score): decoded token IDs (prefix stripped) and score.
        """
        temperatures = self._fallback_temperatures
        self._no_speech_prob = 0.0

        if len(temperatures) <= 1:
            results = self.predict_batch(batch, attn_debug=False)
            token_ids, score, _ = self._extract_result(results)
            return token_ids, score

        token_beg = self.no_timestamps_token_id + 1
        best_token_ids = None
        best_score = None

        for i, t in enumerate(temperatures):
            is_last = i == len(temperatures) - 1
            if t == 0:
                params = dict(top_k=0, top_p=0.0)
            else:
                if self._seed >= 0:
                    torch.manual_seed(self._seed + i)
                params = dict(beam_size=1, temperature=t, top_k=0, top_p=1.0)

            with self._search_params(**params):
                results = self.predict_batch(batch, attn_debug=False)
            token_ids, score, n_tok = self._extract_result(results)

            best_token_ids = token_ids
            best_score = score

            if is_last:
                break

            text_ids = [tid for tid in token_ids if tid < token_beg and tid not in self._tgt_eos_idx]
            decoded_text = self._decode_token_ids(text_ids)
            cr = self._compression_ratio(decoded_text)
            cr_ok = cr <= self._compression_ratio_threshold

            if cr_ok:
                avg_logprob = score / n_tok if n_tok > 0 else 0.0
                lp_ok = avg_logprob >= self._logprob_threshold or self._no_speech_prob >= self._no_speech_threshold
            else:
                avg_logprob = None
                lp_ok = False

            if cr_ok and lp_ok:
                break

            if self.verbose:
                reasons = []
                if not cr_ok:
                    reasons.append(f"compression_ratio={cr:.2f}>{self._compression_ratio_threshold}")
                if not lp_ok and avg_logprob is not None:
                    reasons.append(
                        f"avg_logprob={avg_logprob:.2f}<{self._logprob_threshold}"
                        f" & no_speech_prob={self._no_speech_prob:.2f}<{self._no_speech_threshold}"
                    )
                self._log(f"Fallback: t={t} failed ({', '.join(reasons)}), retrying at t={temperatures[i + 1]}")

        return best_token_ids, best_score

    def _decode_with_fallback_batch(self, batch):
        """Decode a batch of windows once, returning per-row (token_ids, score).

        The temperature-fallback ladder is per file and re-runs the whole
        request, so batched decoding is only used with a single temperature
        and makes exactly one call.
        """
        results = self.predict_batch(batch, attn_debug=False)
        rows = []
        for row in range(len(batch["srclen"])):
            token_ids, score, _ = self._extract_result(results, row=row)
            rows.append((token_ids, score))
        return rows

    def _decode_and_generate(
        self,
        decoder_in,
        enc_out,
        src_len,
        step=None,
        return_attn=False,
        images=None,
    ):
        """Override to apply token suppression after getting log_probs."""
        log_probs, attn = super()._decode_and_generate(
            decoder_in,
            enc_out,
            src_len,
            step=step,
            return_attn=return_attn,
            images=images,
        )

        sot_step = len(self._decoder_prefix_ids) - len(self._sot_sequence)
        if (
            len(self._fallback_temperatures) > 1
            and step is not None
            and step == sot_step
            and self._no_speech_token_id is not None
        ):
            self._no_speech_prob = log_probs[:, self._no_speech_token_id].exp().mean().item()

        # Skip gold scoring (3-D logits) and prefix forcing, where -inf would
        # override the search penalty used to force the prompt tokens.
        prefix_len = len(self._decoder_prefix_ids) - 1
        if step is None or step < prefix_len:
            return log_probs, attn

        if self.suppress_tokens:
            log_probs[:, self.suppress_tokens] = float("-inf")
        if self.vad_mode == "segment":
            log_probs[:, self.no_timestamps_token_id :] = float("-inf")
        if step == prefix_len and self.begin_suppress_tokens:
            log_probs[:, self.begin_suppress_tokens] = float("-inf")

        return log_probs, attn

    def _predict(
        self,
        infer_iter,
        transform=None,
        attn_debug=False,
        align_debug=False,
        phrase_table="",
        streamer=None,
    ):
        """Override _predict to dispatch between timestamp-seeking and
        fallback batch modes for audio data."""
        if self.data_type != "audio":
            return super()._predict(
                infer_iter,
                transform=transform,
                attn_debug=attn_debug,
                align_debug=align_debug,
                phrase_table=phrase_table,
                streamer=streamer,
            )

        all_scores = []
        all_estim = []
        all_predictions = []

        start_time = time()
        self.step0_time = []
        self.warmup_time = []
        device = next(self.model.parameters()).device

        for batch, bucket_idx in infer_iter:
            if batch.get("src_type") == "waveform":
                waveforms = batch["src"]
                files = batch.get("audio_file", ["?"] * len(waveforms))

                def record(segments, word_segments, file_label):
                    if segments:
                        avg_score = sum(seg["score"] for seg in segments) / len(segments)
                    else:
                        avg_score = 0.0

                    output = format_transcription(
                        self.timestamps_output,
                        " ".join(seg["text"] for seg in segments),
                        segments,
                        word_segments,
                        language=self.language,
                        task=self.audio_task or "transcribe",
                    )
                    all_predictions.append([output])
                    all_scores.append([avg_score])
                    all_estim.append([1.0])

                    if self.verbose:
                        self._log(f"Transcribed {len(segments)} segments from {file_label}")

                if len(waveforms) > 1 and self._can_batch_audio():
                    for segments, file_label in zip(self._predict_with_timestamps_batched(waveforms, device), files):
                        record(segments, [], file_label)
                else:
                    for waveform, file_label in zip(waveforms, files):
                        segments, word_segments = self._predict_with_timestamps(waveform, device)
                        record(segments, word_segments, file_label)
            else:
                # Prepend the consumed batch back onto the iterator
                restored_iter = itertools.chain([(batch, bucket_idx)], infer_iter)
                return super()._predict(
                    restored_iter,
                    transform=transform,
                    attn_debug=attn_debug,
                    align_debug=align_debug,
                    phrase_table=phrase_table,
                    streamer=streamer,
                )

        end_time = time()

        if self.report_score and all_scores:
            pred_score_total = sum(s[0] for s in all_scores)
            msg = self._report_score("PRED", pred_score_total, len(all_scores))
            self._log(msg)

        if self.report_time:
            total_time = end_time - start_time
            if len(all_predictions) > 0:
                self._log(f"Prediction time (s): {total_time:.2f}")

        return all_scores, all_estim, all_predictions

    def _speech_spans(self, waveform):
        """None disables detection; an empty list means the recording is silent."""
        if self.no_timestamps_token_id is None:
            raise ValueError("Timestamp-seeking mode requires no_timestamps_token_id in the model config.")
        return None if self.vad_mode == "none" else self._detect_speech(waveform)

    def _speech_windows(self, spans):
        """Queue merged windows for segment mode or raw spans for chunk skipping."""
        if spans is None:
            return None
        if self.vad_mode == "segment":
            gap = self._vad_config.max_merge_gap_ms * self.sample_rate // 1000
            spans = merge_speech_chunks(spans, self.chunk_samples, gap)
        return deque(spans)

    def _next_window(self, seek, total, pending):
        if self.vad_mode == "segment":
            return pending.popleft() if pending else None
        if pending is not None:
            while pending and pending[0].end_sample <= seek:
                pending.popleft()
            if not pending:
                return None
            # Keep Whisper's seek grid and only skip whole non-overlapping windows.
            skip = max(0, pending[0].start_sample - seek) // self.chunk_samples
            seek += skip * self.chunk_samples
        if seek >= total:
            return None
        return AudioChunk(seek, min(seek + self.chunk_samples, total))

    def _padded_window(self, waveform, window):
        start, end = window
        chunk = waveform[start:end]
        if len(chunk) < self.chunk_samples:
            chunk = torch.nn.functional.pad(chunk, (0, self.chunk_samples - len(chunk)))
        return chunk

    def _window_batch(self, audio, device):
        """Apply the same feature extraction to one window or a stack of active windows."""
        mel = log_mel_spectrogram(audio, self._mel_transform, n_frames=self.n_frames)
        if audio.ndim == 1:
            mel = mel.unsqueeze(0)
        return {
            "src": mel.to(device=device, dtype=next(self.model.parameters()).dtype),
            "srclen": torch.full((len(mel),), mel.shape[-1], dtype=torch.long, device=device),
        }

    def _window_result(self, token_ids, score, window):
        start, end = window
        if self.vad_mode == "segment":
            text = self._decode_token_ids([tid for tid in token_ids if tid not in self._tgt_eos_idx]).strip()
            if not text:
                return [], end
            segment = {"start": start / self.sample_rate, "end": end / self.sample_rate, "text": text, "score": score}
            return [segment], end

        segments, delta = self._parse_timestamp_tokens(token_ids, start, self.no_timestamps_token_id + 1)
        for segment in segments:
            segment["score"] = score
        return segments, start + (delta if delta > 0 else self.chunk_samples)

    def _predict_with_timestamps(self, waveform, device):
        """Decode one recording using timestamp seeking or fixed speech intervals.

        Args:
            waveform: 1D float tensor of audio samples
            device: torch device for model inference

        Returns:
            (all_segments, word_segments) where:
            - all_segments: [{"start": float, "end": float,
                              "text": str, "score": float}, ...]
            - word_segments: [{"text": str, "start": float,
                               "end": float}, ...] (empty if word
                              timestamps not requested)
        """
        do_word_timestamps = wants_words(self.timestamps_output)
        spans = self._speech_spans(waveform)
        pending = self._speech_windows(spans)
        total_samples = waveform.shape[0]
        seek = 0
        all_segments = []
        word_segments = []
        history = None
        if self.condition_on_previous_text:
            history = deque(self._initial_prompt_tokens, maxlen=self._max_prompt_length)

        while (window := self._next_window(seek, total_samples, pending)) is not None:
            batch = self._window_batch(self._padded_window(waveform, window), device)
            prefix = self._build_conditioned_prefix(history) if history else self._decoder_prefix_ids
            with self._search_params(_decoder_prefix_ids=prefix, _tgt_start_with=prefix[0]), torch.no_grad():
                token_ids, score = self._decode_with_fallback(batch)

            segments, seek = self._window_result(token_ids, score, window)
            all_segments.extend(segments)

            if do_word_timestamps:
                if self.vad_mode == "chunk_skip" and segments:
                    # Trailing text can extend past the last timestamp used for seeking.
                    end = round(segments[-1]["end"] * self.sample_rate)
                    window = AudioChunk(window.start_sample, min(window.end_sample, end))
                word_segments.extend(self._extract_word_timestamps(token_ids, batch["src"][0], device, window, prefix))

            if history is not None:
                # An EOS in the forced prefix lets search terminate before generating new text.
                history.extend(tid for tid in token_ids if tid not in self._tgt_eos_idx)

        if self.vad_mode == "segment":
            if word_segments:
                trim_word_pauses(word_segments, spans, self.sample_rate)
        else:
            self._clamp_last_end(all_segments, total_samples)
            self._clamp_last_end(word_segments, total_samples)
        return all_segments, word_segments

    def _clamp_last_end(self, entries, total_samples):
        """Timestamp seeking can extend the final entry into the padded audio."""
        duration = round(total_samples / self.sample_rate, 2)
        if entries and entries[-1]["end"] > duration:
            entries[-1]["end"] = duration

    def _predict_with_timestamps_batched(self, waveforms, device):
        """Batched transcription using timestamp seeking or fixed speech intervals.

        Decodes the still-active files together, one chunk window per row.
        Every row advances independently; finished rows leave the batch.
        All rows share the static decoder prefix, so this path requires
        condition_on_previous_text=False.

        Args:
            waveforms: list of 1D float tensors of audio samples
            device: torch device for model inference

        Returns:
            List (one entry per input file) of segment lists, each segment a
            {"start", "end", "text", "score"} dict.
        """
        totals = [waveform.shape[0] for waveform in waveforms]
        pending = [self._speech_windows(self._speech_spans(waveform)) for waveform in waveforms]
        windows = [self._next_window(0, total, queue) for total, queue in zip(totals, pending)]
        segments_per_file = [[] for _ in waveforms]

        while True:
            active = [i for i, window in enumerate(windows) if window is not None]
            if not active:
                break

            chunks = [self._padded_window(waveforms[i], windows[i]) for i in active]
            batch = self._window_batch(torch.stack(chunks), device)

            with torch.no_grad():
                decoded_rows = self._decode_with_fallback_batch(batch)

            for row, i in enumerate(active):
                token_ids, score = decoded_rows[row]
                segments, seek = self._window_result(token_ids, score, windows[i])
                segments_per_file[i].extend(segments)
                windows[i] = self._next_window(seek, totals[i], pending[i])

        if self.vad_mode != "segment":
            for segments, total in zip(segments_per_file, totals):
                self._clamp_last_end(segments, total)
        return segments_per_file

    def _build_conditioned_prefix(self, prev_tokens):
        """Wrap the recording's bounded history in Whisper's prompt tokens."""
        return [self._startofprev_id, *prev_tokens, *self._sot_sequence]

    def _parse_timestamp_tokens(self, token_ids, seek_samples, token_beg):
        """Parse timestamp tokens from decoder output into segments.

        Audio models generate: <|0.00|> text text <|5.00|> text <|10.00|>
        Each timestamp pair delimits a segment. The last timestamp
        determines the seek advancement for the next window.

        Args:
            token_ids: List of decoded token IDs
            seek_samples: Current seek position in samples
            token_beg: First timestamp token ID

        Returns:
            segments: list of {"start": float, "end": float, "text": str}
            seek_delta_samples: how many audio samples to advance
        """
        seek_offset = seek_samples / self.sample_rate
        segments = []
        current_text_tokens = []
        segment_start_time = seek_offset
        last_timestamp_id = None

        for tid in token_ids:
            if tid >= token_beg:
                timestamp = (tid - token_beg) * self.timestamp_resolution + seek_offset
                if current_text_tokens:
                    text = self._decode_token_ids(current_text_tokens)
                    if text.strip():
                        segments.append(
                            {
                                "start": round(segment_start_time, 2),
                                "end": round(timestamp, 2),
                                "text": text.strip(),
                            }
                        )
                    current_text_tokens = []
                segment_start_time = timestamp
                last_timestamp_id = tid
            elif tid in self._tgt_eos_idx:
                break
            else:
                current_text_tokens.append(tid)

        if current_text_tokens:
            text = self._decode_token_ids(current_text_tokens)
            if text.strip():
                segments.append(
                    {
                        "start": round(segment_start_time, 2),
                        "end": round(seek_offset + float(self.chunk_length), 2),
                        "text": text.strip(),
                    }
                )

        if last_timestamp_id is not None:
            token_offset = last_timestamp_id - token_beg
            seek_delta_samples = int(token_offset * self.timestamp_resolution * self.sample_rate)
        else:
            seek_delta_samples = self.chunk_samples

        return segments, seek_delta_samples

    def _decode_token_ids(self, token_ids):
        """Decode token IDs to text using the HuggingFace tokenizer."""
        if self._tokenizer is not None:
            return self._tokenizer.decode(token_ids, skip_special_tokens=True)
        return " ".join(
            self._tgt_vocab.lookup_index(t) for t in token_ids if not self._tgt_vocab.lookup_index(t).startswith("<|")
        )

    def _collect_cross_attention(self, token_ids, mel, device, prefix):
        """Run a teacher-forcing decoder pass to collect cross-attention.

        Args:
            token_ids: list of decoded token IDs (text + timestamp tokens)
            mel: mel spectrogram tensor (n_mels, T)
            device: torch device
            prefix: decoder prompt for alignment

        Returns:
            List of per-layer cross-attention tensors, each
            (1, heads, tgt_len, src_len).
        """
        enc_out, _ = self.model.encoder(mel.unsqueeze(0))

        tgt_ids = prefix + token_ids
        tgt = torch.tensor([tgt_ids], dtype=torch.long, device=device)

        emb = self.model.tgt_emb(tgt)

        # Disable KV cache for full-sequence teacher-forcing pass,
        # then restore clean state so predict_batch can re-init cache
        self.model.decoder._disable_cache()
        try:
            src_pad_mask = torch.zeros((1, 1, enc_out.size(1)), dtype=torch.bool, device=device)
            tgt_pad_mask = torch.zeros((1, 1, tgt.size(1)), dtype=torch.bool, device=device)
            _, attns = self.model.decoder(
                emb,
                enc_out=enc_out,
                src_pad_mask=src_pad_mask,
                tgt_pad_mask=tgt_pad_mask,
                return_attn=True,
                collect_cross_attns=True,
            )
        finally:
            self.model.decoder._disable_cache()

        return attns.get("cross_attns", [])

    @torch.no_grad()
    def _extract_word_timestamps(self, token_ids, mel, device, window, prefix):
        """Replay the window's decode prefix and align all generated text, including the last token."""
        pieces = text_tokens(
            token_ids, self._tgt_vocab, self._tokenizer, self._tgt_eos_idx, self.no_timestamps_token_id + 1
        )
        if not pieces:
            return []

        segmented = self.vad_mode == "segment"
        # Keep the original timestamp-token alignment when it fits. At capacity the
        # final prediction cannot be fed back. As in no-timestamps mode, use the
        # rows that predicted each token, starting with the last prompt row.
        first_row = len(prefix)
        capacity = getattr(self.model.decoder, "kvcache_maxsize", self.max_length)
        if segmented or len(prefix) + len(token_ids) > capacity:
            token_ids = token_ids[:-1]
            first_row -= 1
        elif self.vad_mode == "none":
            # Preserve the padded DTW grid of ordinary timestamp-seeking decodes.
            window = AudioChunk(window.start_sample, window.start_sample + self.chunk_samples)

        attention = self._collect_cross_attention(token_ids, mel, device, prefix)
        heads = [
            attention[layer][0, head, first_row:] for layer, head in self.word_timestamp_heads if layer < len(attention)
        ]
        if not heads:
            return []
        return align_words(
            torch.stack(heads),
            pieces,
            window,
            sample_rate=self.sample_rate,
            resolution=self.timestamp_resolution,
            filter_width=self.median_filter_width,
            exact_times=segmented,
        )
