"""Time a generated transcript on the original recording's sample grid."""

import unicodedata
from itertools import groupby

import numpy as np
import torch

from eole.models.hf_tokenizer_assets import load_alignment_tokenizer
from eole.predict.alignment.ctc import forced_align, label_spans, place_word_boundaries, required_frames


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

    def _words(self, text, language):
        decode = self.tokenizer.decoder.decode
        if not no_space_language(text, language):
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

    def _targets(self, text, language):
        labels, targets = [], []
        for word in self._words(text, language):
            value = unicodedata.normalize("NFKC", word).casefold()
            ids = self.ctc_tokenizer.encode(value, add_special_tokens=False).ids
            start = len(labels)
            labels.extend(i for i in ids if i != self.blank)
            if len(labels) > start:
                targets.append((word, start, len(labels)))
        return targets, labels

    @torch.inference_mode()
    def align(self, text, language, chunk, project):
        """Return word captions and optional segment diagnostics, never synthetic times."""
        targets, labels = self._targets(text, language)
        if not labels:
            return [], {}
        classes, remapped = np.unique(labels + [self.blank], return_inverse=True)
        blank = int(remapped[-1])
        labels = remapped[:-1].tolist()
        length = max(1, (chunk.end_sample - chunk.start_sample) // self.hop)
        frames = (length + self.factor - 1) // self.factor
        # When necessary the reference permits two labels per subsampled frame.
        minimum = required_frames(labels)
        if minimum > 2 * frames:
            return [], self._insufficient_audio(targets, 0)
        logits, boundaries = project(classes, length)
        # Restricting the softmax to target classes shifts every path by the same per-frame constant.
        scores = logits.log_softmax(-1).cpu().numpy()
        step = self.factor
        if minimum > frames:
            scores = scores.repeat(2, axis=0)
            step //= 2
        spans = label_spans(forced_align(scores, labels, blank), blank)
        anchors = [(spans[a][0] * step, spans[b - 1][1] * step) for _, a, b in targets]
        # The last exclusive end is one frame beyond the last mel observation.
        scores = torch.nn.functional.logsigmoid(boundaries).cpu().numpy()
        refined = place_word_boundaries(
            np.concatenate([scores, scores[-1:]]),
            anchors,
            self.config.word_boundary_window_frames,
            self.config.word_boundary_penalty,
            self.config.word_boundary_min_duration_frames,
        )
        diagnostics = {}
        if refined is None:
            diagnostics = {
                "alignment_error": "Infeasible word boundary placement; using CTC times.",
                "unaligned_words": [],
            }

        def seconds(frame):
            sample = chunk.start_sample + min(frame, length) * self.hop
            return min(sample, chunk.end_sample) / self.sample_rate

        words = []
        for (word, _, _), (start, end) in zip(targets, refined or anchors, strict=True):
            left, right = seconds(start), seconds(end)
            if left >= right:
                return words, self._insufficient_audio(targets, len(words))
            words.append(dict(text=word, start=left, end=right))
        return words, diagnostics

    @staticmethod
    def _insufficient_audio(targets, count):
        return {
            "alignment_error": f"Insufficient audio for {len(targets) - count} word(s) of the transcript.",
            "unaligned_words": [{"text": targets[i][0], "index": i} for i in range(count, len(targets))],
        }
