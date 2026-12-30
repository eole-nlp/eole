"""Native Wav2Vec2 inference: one frame grid for transcription and reference alignment."""

import numpy as np
import torch

from eole.models import CheckpointLoader, Wav2Vec2Model
from eole.predict.alignment import build_aligner
from eole.predict.alignment.wav2vec2 import Wav2Vec2WordAligner
from eole.predict.audio_settings import audio_defaults, audio_request
from eole.predict.audio_timestamps import format_transcription, wants_words


class Wav2Vec2CTC:
    """Run the acoustic model on bounded windows without padding or duplicating frames."""

    def __init__(self, model, vocabs, model_config):
        if model.ctc_head is None:
            raise ValueError("Wav2Vec2 transcription and alignment require a CTC head.")
        self.model = model
        self.sample_rate = model_config.encoder.sample_rate
        self.aligner = Wav2Vec2WordAligner(
            vocabs, model_config.word_delimiter_token, self.sample_rate, model.encoder.stride
        )
        self.window = max(1, 30 * self.sample_rate // model.encoder.stride)
        self.context = 2 * self.sample_rate // model.encoder.stride

    @classmethod
    def from_checkpoint(cls, model_config, vocabs, config, device):
        model = Wav2Vec2Model.build(model_config, vocabs, config)
        CheckpointLoader(model, running_config=config, vocabs=vocabs).load(
            config.get_model_path(), device=device, strict=True
        )
        model._prepare_for_inference(config)
        return cls(model, vocabs, model_config)

    def _scores(self, waveform):
        encoder = self.model.encoder
        frames = encoder.output_lengths(len(waveform))
        for start in range(0, frames, self.window):
            stop = min(start + self.window, frames)
            left, right = max(0, start - self.context), min(frames, stop + self.context)
            # Retain the true tail for waveform normalisation on the final window.
            end = len(waveform) if right == frames else (right - 1) * encoder.stride + encoder.receptive_field
            clip = waveform[left * encoder.stride : end].to(self.model.ctc_head.weight.device)
            logits = self.model.emissions(clip.unsqueeze(0))[0, start - left : stop - left]
            scores = logits.float().log_softmax(-1).cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError("Wav2Vec2 produced non-finite CTC scores.")
            yield scores

    @torch.inference_mode()
    def align_audio(self, waveform, text, *, language=None, refine_word_timestamps=None):
        if refine_word_timestamps:
            raise ValueError("Wav2Vec2 supports CTC timing only, without boundary refinement.")
        return self.aligner.align(text, list(self._scores(waveform)))

    def target_counts(self, texts, language):
        return [len(self.aligner.words(text)) for text in texts]

    @torch.inference_mode()
    def transcribe(self, waveform):
        path = []
        total = 0.0
        for scores in self._scores(waveform):
            path.append(scores.argmax(axis=1))
            total += scores.max(axis=1).sum(dtype=np.float64)
        if not path:
            raise ValueError(f"Wav2Vec2 needs at least {self.model.encoder.receptive_field} samples.")
        labels = np.concatenate(path)
        return self.aligner.decode(labels), float(total / len(labels))


class Wav2Vec2Predictor:
    """Greedy CTC prediction needs neither a text decoder nor a search strategy."""

    def __init__(self, model, vocabs, config, model_config, **kwargs):
        if config.data_type != "audio" or config.report_align:
            raise ValueError("Wav2Vec2 requires data_type='audio' without report_align.")
        self.model = model
        self.vocabs = vocabs
        self.ctc = Wav2Vec2CTC(model, vocabs, model_config)
        self.sample_rate = self.ctc.sample_rate
        self.external_aligner = build_aligner(config, self.sample_rate, model.ctc_head.weight.device)
        self._defaults = audio_defaults(config)
        self.update_settings()

    def update_settings(self, **kwargs):
        request = audio_request(self._defaults, kwargs)
        if request.beam_size != 1 or request.top_k not in (0, 1) or request.top_p:
            raise ValueError("Wav2Vec2 supports greedy CTC decoding only (beam_size=1).")
        if (
            request.task == "translate"
            or request.initial_prompt
            or request.condition_on_previous_text
            or request.transcript_mode != "verbatim"
        ):
            raise ValueError("Wav2Vec2 supports only unprompted transcription in the checkpoint language.")
        self.language = request.language
        self.timestamps_output = request.timestamps
        self.refine_word_timestamps = request.refine_word_timestamps

    def align_audio(self, waveform, text, *, language=None, refine_word_timestamps=None):
        return self.ctc.align_audio(waveform, text, language=language, refine_word_timestamps=refine_word_timestamps)

    def _predict(self, infer_iter, transform=None, attn_debug=False, align_debug=False, streamer=None):
        scores, predictions = [], []
        for batch, _ in infer_iter:
            for waveform in batch["src"]:
                words, score = self.ctc.transcribe(waveform)
                text = " ".join(word["text"] for word in words)
                segments = []
                if words:
                    segments.append(dict(start=words[0]["start"], end=words[-1]["end"], text=text, score=score))
                if self.external_aligner and segments and wants_words(self.timestamps_output):
                    words = self.external_aligner.align_segments(
                        waveform, segments, offset=0, language=self.language, refine=self.refine_word_timestamps
                    )
                output = format_transcription(
                    self.timestamps_output,
                    text,
                    segments,
                    words if wants_words(self.timestamps_output) else [],
                    language=self.language,
                    task="transcribe",
                )
                scores.append([score])
                predictions.append([output])
        return scores, [[1.0] for _ in scores], predictions
