"""Prompted speech transcription for Cohere Transcribe 2."""

from heapq import nlargest
from itertools import pairwise, product, zip_longest
from operator import itemgetter
from pathlib import Path
from unicodedata import category, east_asian_width

import torch

from eole.inputters.audio_chunking import build_audio_chunker, chunks_with_speech, merge_speech_chunks
from eole.inputters.audio_utils import NormalizedLogMel
from eole.inputters.audio_vad import build_speech_detector
from eole.predict.alignment.cohere import CohereWordAligner, is_han_or_kana
from eole.predict.audio_settings import audio_defaults, audio_request, search_settings
from eole.predict.audio_timestamps import format_transcription, wants_words
from eole.predict.translator import Translator


def _is_cjk_boundary(chars):
    # Digits and shared punctuation take their spacing from the adjacent script (29岁 vs 29 years).
    for char in chars:
        if char.isdecimal():
            continue
        if not category(char).startswith("P"):
            return is_han_or_kana(char)
        if east_asian_width(char) in ("W", "F", "H"):
            return True
    return False


def _join_transcriptions(texts, language):
    texts = [text for text in map(str.strip, texts) if text]
    if language not in (None, "auto"):
        return ("" if language in ("zh", "ja") else " ").join(texts)
    parts = texts[:1]
    for left, right in pairwise(texts):
        if not (_is_cjk_boundary(reversed(left)) and _is_cjk_boundary(right)):
            parts.append(" ")
        parts.append(right)
    return "".join(parts)


def _extend_hypotheses(hypotheses, choices, n_best):
    # Independent chunks give every prefix the same continuations, so pruning by total score is exact.
    candidates = (
        (total + segment["score"], history, segment, words)
        for (total, history), (segment, words) in product(hypotheses, choices)
    )
    best = nlargest(n_best, candidates, key=itemgetter(0))
    return [(total, history + [(segment, words)]) for total, history, segment, words in best]


class PromptedTranscriptionPredictor(Translator):
    """Decode independent, variable-length speech chunks with a structured prompt."""

    def __init__(self, model, vocabs, config, model_config, **kwargs):
        from tokenizers import Tokenizer

        super().__init__(model, vocabs, config, model_config, **kwargs)
        if self.data_type != "audio" or self.report_align:
            raise ValueError("Cohere Transcribe requires data_type='audio' without report_align.")
        audio = model_config.audio_features
        self.features = NormalizedLogMel(audio, model_config.encoder.num_mel_bins)
        self.sample_rate = audio.sample_rate
        self.chunker = build_audio_chunker(audio)
        self.chunk_samples = round(audio.chunk_length * self.sample_rate)
        self._vad_config = config.vad
        self._detect_speech = build_speech_detector(config.vad, self.sample_rate, token=config.hf_token)
        self.max_length_ratio = 0
        self.tgt_file_prefix = True
        self.prompt_template = model_config.decoder_prompt
        self.languages = model_config.languages
        self.auto_language_token = model_config.auto_language_token
        self._defaults = audio_defaults(config)
        tokenizer_path = Path(config.get_model_path()) / "tokenizer.json"
        if not tokenizer_path.is_file():
            path = config.transforms_configs and config.transforms_configs.huggingface_tokenize.path
            if not path or not Path(path).is_file():
                raise ValueError("Cohere Transcribe requires tokenizer.json; reconvert with --tokenizer hf.")
            tokenizer_path = Path(path)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.model_config = model_config
        self.alignment_path = tokenizer_path.parent / "alignment_tokenizer/tokenizer.json"
        self.aligner = None
        self.update_settings()

    def _word_aligner(self):
        if self.aligner is None:
            if self.model.alignment_head is None or not self.alignment_path.is_file():
                raise ValueError("Native word timestamps require alignment heads and tokenizer; reconvert the model.")
            self.aligner = CohereWordAligner(self.tokenizer, self.alignment_path, self.model_config)
        return self.aligner

    def _audio_request(self, overrides):
        request = audio_request(self._defaults, overrides, self._vad_config)
        if request.language not in (None, "auto") and request.language not in self.languages:
            raise ValueError(f"Unsupported transcription language: {request.language}")
        return request

    def update_settings(self, **kwargs):
        request = self._audio_request(kwargs)
        language = request.language
        if request.task == "translate" or request.initial_prompt or request.condition_on_previous_text:
            raise ValueError("Cohere Transcribe supports transcription without text prompts or previous context.")
        language_token = self.auto_language_token if language in (None, "auto") else language
        prefix = [
            self._tgt_vocab.lookup_token(token.format(language=language_token, transcript_mode=request.transcript_mode))
            for token in self.prompt_template
        ]
        if self._tgt_unk_idx in prefix or prefix[0] != self._tgt_start_with:
            raise ValueError("The transcription prompt does not match the model vocabulary or decoder start token.")
        if not len(prefix) <= request.max_length <= self.model.decoder.kvcache_maxsize:
            raise ValueError("max_length must allow a full transcription prompt and fit within decoder capacity.")
        search = search_settings(request, self._tgt_vocab)
        if wants_words(request.timestamps):
            self._word_aligner()
        super().update_settings(**search)
        self.language = language
        self.transcript_mode = request.transcript_mode
        self.vad_mode = request.vad_mode
        self.timestamps_output = request.timestamps
        self.refine_word_timestamps = request.refine_word_timestamps
        self._prefix = prefix

    def _chunks(self, waveform, vad_mode):
        if len(waveform) < self.features.min_samples:
            raise ValueError("Audio must contain at least two feature hops.")
        if vad_mode == "none":
            return self.chunker(waveform)
        speech = self._detect_speech(waveform)
        if not speech:
            return []
        if vad_mode == "chunk_skip":
            return chunks_with_speech(self.chunker(waveform), speech)
        gap = self._vad_config.max_merge_gap_ms * self.sample_rate // 1000
        return merge_speech_chunks(speech, self.chunk_samples, gap)

    def align_audio(self, waveform, text, *, language, refine_word_timestamps):
        """Project one chunk at a time, without decoding or changing transcription settings."""
        overrides = {"language": language, "refine_word_timestamps": refine_word_timestamps}
        request = self._audio_request({key: value for key, value in overrides.items() if value is not None})
        aligner = self._word_aligner()
        waveform = waveform.cpu()
        # Reference alignment needs the full timeline, regardless of transcription settings.
        chunks = self._chunks(waveform, "none")
        refine = request.refine_word_timestamps

        def project(chunk, classes, length):
            clip = waveform[chunk.start_sample : chunk.end_sample]
            batch = self.features.batch([clip], self._dev)
            hidden = self.model.encode_for_alignment(batch["src"], batch["srclen"], refine=refine)
            return self.model.alignment_head(hidden, 0, batch["src"][0, :, :length], classes, refine=refine)

        words, diagnostics = aligner.align_recording(text, request.language, chunks, project)
        return {"text": text, "words": words, "alignment_error": None, "unaligned_words": [], **diagnostics}

    def _run_encoder(self, batch):
        if not wants_words(self.timestamps_output):
            return super()._run_encoder(batch)
        # Keep only the requested block outputs, once per input (not per beam).
        memory, lengths, hidden = self.model.encode_audio(
            batch["src"], batch["srclen"], with_alignment=True, refine_alignment=self.refine_word_timestamps
        )
        batch["alignment_states"] = hidden
        return batch["src"], None, memory, lengths

    def predict_batch(self, batch, attn_debug=False, streamer=None):
        prefix = torch.tensor(self._prefix, device=batch["src"].device)
        batch = {**batch, "tgt": prefix.expand(len(batch["srclen"]), -1)}
        return super().predict_batch(batch, attn_debug, streamer)

    def _decode_segments(self, chunk, result, row):
        def project(classes, length):
            batch = result["batch"]
            mel = batch["src"][row, :, :length]
            return self.model.alignment_head(
                batch["alignment_states"], row, mel, classes, refine=self.refine_word_timestamps
            )

        # Predictions include the forced prompt except for its decoder start token.
        prefix_length = len(self._prefix) - 1
        tokens = [ids[prefix_length:].tolist() for ids in result["predictions"][row]]
        texts = self.tokenizer.decode_batch(tokens, skip_special_tokens=True)
        for text, score in zip(texts, result["scores"][row], strict=True):
            segment = {
                "start": chunk.start_sample / self.sample_rate,
                "end": chunk.end_sample / self.sample_rate,
                "text": text.strip(),
                "score": float(score),
            }
            words = []
            if wants_words(self.timestamps_output):
                words, diagnostics = self.aligner.align(segment["text"], self.language, chunk, project)
                segment.update(diagnostics)
            yield segment, words

    def _predict_waveforms(self, waveforms, attn_debug, streamer):
        waveforms = [waveform.cpu() for waveform in waveforms]
        spans = [self._chunks(waveform, self.vad_mode) for waveform in waveforms]
        captions = [[(0.0, [])] for _ in waveforms]
        for step in zip_longest(*spans):
            active = [(i, chunk) for i, chunk in enumerate(step) if chunk is not None]
            clips = [waveforms[i][chunk.start_sample : chunk.end_sample] for i, chunk in active]
            result = self.predict_batch(self.features.batch(clips, self._dev), attn_debug, streamer)
            for row, (index, chunk) in enumerate(active):
                choices = self._decode_segments(chunk, result, row)
                captions[index] = _extend_hypotheses(captions[index], choices, self.n_best)
            del result  # Release encoder taps before encoding the next set of chunks.

        for chunks, hypotheses in zip(spans, captions):
            scores, texts = [], []
            if not chunks:
                hypotheses *= self.n_best
            for total, history in hypotheses:
                segments = [segment for segment, _ in history]
                words = [word for _, group in history for word in group]
                scores.append(total / max(1, len(segments)))
                text = _join_transcriptions([s["text"] for s in segments], self.language)
                texts.append(
                    format_transcription(
                        self.timestamps_output,
                        text,
                        segments,
                        words,
                        language=self.language,
                        task="transcribe",
                    )
                )
            yield scores, [1.0] * len(scores), texts

    def _predict(self, infer_iter, transform=None, attn_debug=False, align_debug=False, phrase_table="", streamer=None):
        scores, estims, texts = [], [], []
        self.step0_time = []
        self.warmup_time = []
        for batch, _ in infer_iter:
            for score, estim, text in self._predict_waveforms(batch["src"], attn_debug, streamer):
                scores.append(score)
                estims.append(estim)
                texts.append(text)
        return scores, estims, texts
