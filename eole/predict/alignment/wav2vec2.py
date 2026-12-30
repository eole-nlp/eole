"""Character CTC decoding and forced word alignment on the Wav2Vec2 sample grid."""

import unicodedata
from itertools import groupby

import numpy as np

from eole.inputters.vocab_io import validate_ctc_tokens
from eole.predict.alignment.ctc import align_chunks, forced_align, label_spans, required_frames


class Wav2Vec2WordAligner:
    def __init__(self, vocabs, delimiter, sample_rate, stride):
        self.tokens = vocabs["tgt"].ids_to_tokens
        ids = {token: i for i, token in enumerate(self.tokens)}
        specials = vocabs.get("specials", {})
        validate_ctc_tokens(ids, specials, delimiter)
        # VoxPopuli's config.pad_token_id can disagree with the tokenizer's actual blank.
        self.blank = ids[specials["pad_token"]]
        self.delimiter = ids[delimiter]
        self.special_ids = {ids[token] for token in specials.values() if token in ids}
        self.characters = {token: i for token, i in ids.items() if i != self.delimiter and i not in self.special_ids}
        self.sample_rate = sample_rate
        self.stride = stride

    def _word(self, text, start, stop):
        return {
            "text": text,
            "start": start * self.stride / self.sample_rate,
            "end": stop * self.stride / self.sample_rate,
        }

    def decode(self, path):
        """Collapse the complete greedy path once, including runs across chunk seams."""
        spans = (span for span in label_spans(path, self.blank) if path[span[0]] not in self.special_ids)
        words = []
        for separator, group in groupby(spans, lambda span: path[span[0]] == self.delimiter):
            if separator:
                continue
            letters = list(group)
            text = "".join(self.tokens[path[start]] for start, _ in letters)
            words.append(self._word(text, letters[0][0], letters[-1][1]))
        return words

    def _labels(self, word):
        ids = []
        for char in unicodedata.normalize("NFC", word).replace("’", "'"):
            for form in (char, char.lower(), char.upper()):
                if form in self.characters:
                    ids.append(self.characters[form])
                    break
            else:
                # Never time a partial word such as 'B' in 'B52'.
                if char.isalnum() or unicodedata.category(char).startswith("M"):
                    return []
        return ids

    @staticmethod
    def words(text):
        return [word for word in text.split() if not all(unicodedata.category(c).startswith("P") for c in word)]

    def align(self, text, scores):
        """Time original words, keeping unsupported or unreachable targets explicit."""
        targets, labels = [], []
        for word in self.words(text):
            ids = self._labels(word)
            if ids and labels:
                labels.append(self.delimiter)
            targets.append((word, len(labels), len(labels) + len(ids)))
            labels.extend(ids)

        spans = []
        if labels and required_frames(labels) <= sum(map(len, scores)):
            if any(np.any(chunk.argmax(axis=1) != self.blank) for chunk in scores):
                if len(scores) == 1:
                    spans = label_spans(forced_align(scores[0], labels, self.blank), self.blank)
                else:
                    spans = align_chunks(scores, labels, self.blank)

        words, missing = [], []
        for index, (word, start, stop) in enumerate(targets):
            if start == stop or stop > len(spans):
                missing.append({"text": word, "index": index})
            else:
                words.append(self._word(word, spans[start][0], spans[stop - 1][1]))
        error = f"Could not align {len(missing)} word(s) to Wav2Vec2 CTC emissions." if missing else None
        return {"text": text, "words": words, "alignment_error": error, "unaligned_words": missing}
