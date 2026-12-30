"""Time generated or supplied transcripts on the original recording's sample grid."""

import unicodedata
from bisect import bisect_right
from itertools import accumulate, groupby, pairwise

import numpy as np
import torch

from eole.inputters.audio_chunking import build_audio_chunker
from eole.inputters.audio_utils import NormalizedLogMel, transcription_language
from eole.models import AudioAlignmentModel
from eole.models.hf_tokenizer_assets import load_alignment_tokenizer
from eole.predict.alignment.ctc import align_chunks, forced_align, label_spans, place_word_boundaries, required_frames

# Han and kana ranges used by the processor when auto-detection returns no language ID.
_HAN_KANA_RANGES = (
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2B73F),
    (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF),
    (0xF900, 0xFAFF),
    (0x2F800, 0x2FA1F),
    (0x3040, 0x30FF),
    (0x31F0, 0x31FF),
    (0xFF66, 0xFF9F),
)


def is_han_or_kana(char):
    code = ord(char)
    return any(low <= code <= high for low, high in _HAN_KANA_RANGES)


def no_space_language(text, language):
    if language not in (None, "auto"):
        return language in ("zh", "ja")
    letters = [char for char in text if char.isalpha()]
    return 2 * sum(map(is_han_or_kana, letters)) > len(letters)


class CohereWordAligner:
    def __init__(self, tokenizer, tokenizer_path, model_config):
        from tokenizers import pre_tokenizers

        self.config = model_config.alignment_head
        self.tokenizer = tokenizer
        self.ctc_tokenizer = load_alignment_tokenizer(tokenizer_path, self.config)
        self.ctc_tokenizer.encode_special_tokens = True
        marker = self.config.word_start_token
        self.blank = self.ctc_tokenizer.token_to_id(marker)
        self.splitter = pre_tokenizers.Metaspace(replacement=marker, prepend_scheme="never", split=True)
        self.factor = model_config.encoder.subsampling_factor
        self.hop = model_config.audio_features.hop_length
        self.sample_rate = model_config.audio_features.sample_rate

    def _words(self, text, no_spaces):
        decode = self.tokenizer.decoder.decode
        if not no_spaces:
            normalized = self.tokenizer.normalizer.normalize_str(text)
            for piece, _ in self.splitter.pre_tokenize_str(normalized):
                yield decode([piece])
            return

        pieces = self.tokenizer.encode(text, add_special_tokens=False).tokens
        for is_bytes, group in groupby(pieces, key=lambda piece: piece.startswith("<0x")):
            if is_bytes:
                # Decode each UTF-8 byte run together, then time each recovered character separately.
                yield from decode(list(group))
            else:
                for piece in group:
                    yield decode([piece])

    def _targets(self, text, language, *, no_spaces=None):
        if no_spaces is None:
            no_spaces = no_space_language(text, language)
        labels, targets = [], []
        for word in self._words(text, no_spaces):
            value = unicodedata.normalize("NFKC", word).casefold()
            ids = self.ctc_tokenizer.encode(value, add_special_tokens=False).ids
            start = len(labels)
            labels.extend(i for i in ids if i != self.blank)
            if len(labels) > start:
                targets.append((word, start, len(labels)))
        return targets, labels

    def target_counts(self, texts, language):
        # Infer the script once for the whole window, not independently for each segment.
        no_spaces = no_space_language(" ".join(texts), language)
        return [len(self._targets(text, language, no_spaces=no_spaces)[0]) for text in texts]

    def align(self, text, language, chunk, project):
        """Time a decoded chunk using the encoder states already held by the predictor."""
        return self.align_recording(text, language, [chunk], lambda _, classes, length: project(classes, length))

    @torch.inference_mode()
    def align_recording(self, text, language, chunks, project):
        """Align one transcript, keeping only compact CPU scores between chunks.

        ``project(chunk, classes, length)`` returns CTC logits for the requested classes
        and optional boundary logits for the chunk's valid mel frames.
        """

        targets, labels = self._targets(text, language)
        if not labels:
            return [], {}
        if not chunks:
            return [], self._diagnostics(targets, 0)
        classes, remapped = np.unique(labels + [self.blank], return_inverse=True)
        blank = int(remapped[-1])
        labels = remapped[:-1].tolist()
        lengths = [max(1, (c.end_sample - c.start_sample) // self.hop) for c in chunks]
        split = 1
        if len(chunks) == 1:
            # For fast speech the single-chunk algorithm can split each CTC frame in two.
            frames = (lengths[0] + self.factor - 1) // self.factor
            minimum = required_frames(labels)
            if minimum > 2 * frames:
                return [], self._diagnostics(targets, 0)
            if minimum > frames:
                split = 2

        scores, boundaries = [], []
        for chunk, length in zip(chunks, lengths):
            logits, boundary = project(chunk, classes, length)
            # Restricting the softmax shifts every path by the same per-frame constant.
            scores.append(logits.log_softmax(-1).cpu().numpy())
            if boundary is not None:
                boundaries.append(torch.nn.functional.logsigmoid(boundary).cpu().numpy())

        offsets = list(accumulate(lengths, initial=0))
        if len(chunks) == 1:
            emissions = scores[0] if split == 1 else scores[0].repeat(2, axis=0)
            step = self.factor // split
            path = forced_align(emissions, labels, blank)
            spans = [(a * step, b * step) for a, b in label_spans(path, blank)]
        else:
            # Subsampling rounds up independently in each chunk. Its last frame may be short.
            grid = [frame for start, end in pairwise(offsets) for frame in range(start, end, self.factor)]
            grid.append(offsets[-1])
            spans = [(grid[a], grid[b]) for a, b in align_chunks(scores, labels, blank)]

        # Only complete words can be timed when a reference extends beyond the audio.
        anchors = [(spans[a][0], spans[b - 1][1]) for _, a, b in targets if b <= len(spans)]
        times = self._refine(anchors, boundaries) if boundaries else anchors
        fallback = times is None
        if fallback:
            times = anchors
        words = self._timed_words(targets, times, chunks, offsets)
        return words, self._diagnostics(targets, len(words), fallback=fallback)

    def _refine(self, anchors, boundaries):
        # The last exclusive end is one frame beyond the last mel observation.
        return place_word_boundaries(
            np.concatenate([*boundaries, boundaries[-1][-1:]]),
            anchors,
            self.config.word_boundary_window_frames,
            self.config.word_boundary_penalty,
            self.config.word_boundary_min_duration_frames,
        )

    def _timed_words(self, targets, times, chunks, offsets):
        def seconds(frame):
            # The final exclusive end belongs to the last chunk, even for a partial frame.
            index = bisect_right(offsets, frame, hi=len(chunks)) - 1
            chunk = chunks[index]
            local_frame = min(frame, offsets[index + 1]) - offsets[index]
            return min(chunk.start_sample + local_frame * self.hop, chunk.end_sample) / self.sample_rate

        words = []
        for (word, _, _), (start, end) in zip(targets, times):
            left, right = seconds(start), seconds(end)
            if left >= right:
                break
            words.append(dict(text=word, start=left, end=right))
        return words

    @staticmethod
    def _diagnostics(targets, count, *, fallback=False):
        errors = []
        if count < len(targets):
            errors.append(f"Insufficient audio for {len(targets) - count} word(s) of the transcript.")
        if fallback:
            errors.append("Infeasible word boundary placement; using CTC times.")
        if not errors:
            return {}
        return {
            "alignment_error": " ".join(errors),
            "unaligned_words": [{"text": targets[i][0], "index": i} for i in range(count, len(targets))],
        }


class CohereAlignment:
    """Reference timing using a transcription model's encoder or just its alignment layers."""

    def __init__(self, model, model_config, aligner, features, chunker, device):
        self.model = model
        self.model_config = model_config
        self.aligner = aligner
        self.features = features
        self.chunker = chunker
        self.device = device
        self.sample_rate = model_config.audio_features.sample_rate

    @classmethod
    def from_checkpoint(cls, model_config, aligner, config, device):
        model = AudioAlignmentModel.for_alignment(model_config, config, device)
        audio = model_config.audio_features
        features = NormalizedLogMel(audio, model_config.encoder.num_mel_bins)
        return cls(model, model_config, aligner, features, build_audio_chunker(audio), device)

    def target_counts(self, texts, language):
        return self.aligner.target_counts(texts, language)

    @torch.inference_mode()
    def align_audio(self, waveform, text, *, language=None, refine_word_timestamps=None):
        transcription_language(self.model_config, language)
        waveform = waveform.cpu()
        refine = True if refine_word_timestamps is None else refine_word_timestamps

        def project(chunk, classes, length):
            clip = waveform[chunk.start_sample : chunk.end_sample]
            batch = self.features.batch([clip], self.device)
            hidden = self.model.encode_for_alignment(batch["src"], batch["srclen"], refine=refine)
            return self.model.alignment_head(hidden, 0, batch["src"][0, :, :length], classes, refine=refine)

        # Do not time a tiny committed tail using only the frontend's STFT padding.
        chunks = self.chunker(waveform) if len(waveform) >= self.features.min_samples else []
        words, diagnostics = self.aligner.align_recording(text, language, chunks, project)
        return {"text": text, "words": words, "alignment_error": None, "unaligned_words": [], **diagnostics}
