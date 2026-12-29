"""Audio corpus classes for inference and training data loading."""

import wave
from contextlib import nullcontext, suppress

from eole.utils.logging import logger


def _sample_count(path, sample_rate):
    # Prepared PCM WAVs have an exact frame count. Other formats and resampling
    # need the same decoder as training, not a duration estimate.
    if not path:
        raise ValueError("empty audio path")
    if path.lower().endswith(".wav"):
        with suppress(wave.Error, EOFError), wave.open(path, "rb") as wav:
            if wav.getframerate() == sample_rate:
                frames = wav.getnframes()
                if frames:
                    wav.setpos(frames - 1)
                    if len(wav.readframes(1)) != wav.getnchannels() * wav.getsampwidth():
                        raise ValueError("truncated WAV file")
                return frames
    from eole.inputters.audio_utils import load_audio

    return len(load_audio(path, sample_rate=sample_rate))


def _check_clip_length(path, samples, features):
    minimum = 2 * features.hop_length
    maximum = round(features.chunk_length * features.sample_rate)
    if not minimum <= samples <= maximum:
        raise ValueError(
            f"{path}: expected {minimum} to {maximum} samples at {features.sample_rate} Hz "
            f"per transcript, got {samples}"
        )


class AudioCorpus(object):
    """Read an audio path list, or infer from paths, encoded bytes or mono waveforms."""

    def __init__(self, name, src, is_train=False):
        self.id = name
        self.src = src
        self.is_train = is_train

    def load(self, offset=0, stride=1):
        sources = nullcontext(self.src) if isinstance(self.src, list) else open(self.src, encoding="utf-8")
        with sources as stream:
            for i, source in enumerate(stream):
                if (i // stride) % stride == offset:
                    yield {"audio_path": source.strip() if isinstance(source, str) else source}

    def __str__(self):
        src = f"{len(self.src)} inputs" if isinstance(self.src, list) else self.src
        return f"{type(self).__name__}({self.id}, {src})"


class AudioTextCorpus(object):
    """Corpus that reads parallel audio file paths and text transcriptions.

    path_src contains one audio file path per line,
    path_tgt contains the corresponding transcription text per line.
    """

    def __init__(self, name, path_src, path_tgt, path_sco=None):
        if not path_src or not path_tgt:
            raise ValueError(f"{name}: audio training requires path_src and path_tgt.")
        self.id = name
        self.src = path_src
        self.tgt = path_tgt
        self.sco = path_sco
        counts = {}
        for path in (path_src, path_tgt, path_sco):
            if path is not None:
                with open(path, encoding="utf-8") as stream:
                    counts[path] = sum(1 for _ in stream)
        if len(set(counts.values())) != 1:
            details = ", ".join(f"{path} ({count} line{'s' if count != 1 else ''})" for path, count in counts.items())
            raise ValueError(f"{name}: mismatched line counts: {details}")
        if not counts[path_src]:
            raise ValueError(f"{name}: empty audio corpus: {path_src}, {path_tgt}")

    def validate_transcriptions(self, features, tokenizer, target):
        """Check paired clips and transcripts once before starting data loader workers."""
        logger.info("Checking audio and transcripts in %s and %s", self.src, self.tgt)
        for line, example in enumerate(self.load(), 1):
            try:
                ids, _ = tokenizer.tokenize_string(example["tgt"], side="tgt")
                target.validate(ids)
            except ValueError as error:
                raise ValueError(f"{self.tgt}:{line}: {error}") from error
            path = example["audio_path"]
            location = f"{self.src}:{line}: {path}"
            try:
                samples = _sample_count(path, features.sample_rate)
            except (OSError, RuntimeError, ValueError) as error:
                raise ValueError(f"{location}: {error}") from error
            _check_clip_length(location, samples, features)

    def load(self, offset=0, stride=1):
        from eole.inputters.text_corpus import exfile_open

        with open(self.src, mode="r", encoding="utf-8") as fs, open(
            self.tgt, mode="r", encoding="utf-8"
        ) as ft, exfile_open(self.sco, mode="rb") as fsco:
            for i, ((sline, tline), scoline) in enumerate(zip(zip(fs, ft, strict=True), fsco)):
                if (i // stride) % stride == offset:
                    if scoline is not None:
                        scoline = float(scoline.strip().decode("utf-8"))
                    else:
                        scoline = 1.0
                    yield {
                        "audio_path": sline.strip(),
                        "tgt": tline.strip(),
                        "sco": scoline,
                    }

    def __str__(self):
        cls_name = type(self).__name__
        return f"{cls_name}({self.id}, {self.src}, {self.tgt})"


class AudioCorpusIterator(object):
    """Iterator that loads audio and yields raw waveforms for prediction.

    Yields one raw waveform per audio file. The seeking loop in
    AudioPredictor handles windowing and mel computation.
    """

    def __init__(
        self,
        corpus,
        transform,
        skip_empty_level="warning",
        stride=1,
        offset=0,
        is_train=False,
        sample_rate=16000,
    ):
        self.cid = corpus.id
        self.corpus = corpus
        self.transform = transform
        self.skip_empty_level = skip_empty_level
        self.stride = stride
        self.offset = offset
        self.is_train = is_train
        self.sample_rate = sample_rate

    def _process(self, stream):
        import torch
        from eole.inputters.audio_utils import load_audio

        for i, example in enumerate(stream):
            source = example["audio_path"]
            line_number = i * self.stride + self.offset
            if isinstance(source, torch.Tensor):
                if source.ndim != 1 or not source.is_floating_point():
                    raise ValueError("Expected a mono floating-point waveform at the model sample rate.")
                audio = source
            else:
                audio = load_audio(source, sample_rate=self.sample_rate)

            yield {
                "src": audio,
                "src_type": "waveform",
                "tgt": None,
                "audio_file": source if isinstance(source, str) else "<memory>",
                "cid": self.cid,
                "cid_line_number": line_number,
            }, self.transform, self.cid

    def __iter__(self):
        corpus_stream = self.corpus.load(stride=self.stride, offset=self.offset)
        yield from self._process(corpus_stream)


class AudioTextCorpusIterator(object):
    """Iterator that loads audio, computes mel spectrograms, and pairs with text.

    Whisper uses fixed windows. Prompted transcription keeps valid frame
    lengths and pads only after computing the features for each clip.
    """

    def __init__(
        self,
        corpus,
        transform,
        skip_empty_level="warning",
        stride=1,
        offset=0,
        is_train=False,
        sample_rate=16000,
        num_mel_bins=80,
        n_fft=400,
        hop_length=160,
        chunk_length=30,
        audio_features=None,
    ):
        self.cid = corpus.id
        self.corpus = corpus
        self.transform = transform
        self.skip_empty_level = skip_empty_level
        self.stride = stride
        self.offset = offset
        self.is_train = is_train
        self.sample_rate = sample_rate
        self.num_mel_bins = num_mel_bins
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.chunk_length = chunk_length
        self.chunk_samples = round(chunk_length * sample_rate)
        self.n_frames = self.chunk_samples // hop_length
        self._mel_transform = None
        self.audio_features = audio_features
        self.features = None
        if audio_features is not None:
            from eole.inputters.audio_utils import NormalizedLogMel

            self.features = NormalizedLogMel(audio_features, num_mel_bins)

    def _get_mel_transform(self):
        if self._mel_transform is None:
            from eole.inputters.audio_utils import MelSpectrogram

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
        return self._mel_transform

    def _process(self, stream):
        import torch
        from eole.inputters.audio_utils import load_audio, log_mel_spectrogram

        for i, example in enumerate(stream):
            audio_path = example["audio_path"]
            line_number = i * self.stride + self.offset

            audio = load_audio(audio_path, sample_rate=self.sample_rate)

            if self.features is not None:
                _check_clip_length(audio_path, len(audio), self.audio_features)
                mel, length = self.features(audio)
            else:
                if audio.shape[0] < self.chunk_samples:
                    audio = torch.nn.functional.pad(audio, (0, self.chunk_samples - audio.shape[0]))
                else:
                    audio = audio[: self.chunk_samples]
                mel = log_mel_spectrogram(audio, self._get_mel_transform(), self.n_frames)
                length = self.n_frames

            yield {
                "mel": mel,
                "mel_length": length,
                "src": "",
                "tgt": example["tgt"],
                "sco": example.get("sco", 1.0),
                "cid": self.cid,
                "cid_line_number": line_number,
            }, self.transform, self.cid

    def __iter__(self):
        corpus_stream = self.corpus.load(stride=self.stride, offset=self.offset)
        yield from self._process(corpus_stream)
