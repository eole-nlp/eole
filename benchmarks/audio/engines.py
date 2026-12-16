"""Optional transcription backends, imported only by their own benchmark process.

Every adapter consumes a list of 16 kHz mono float32 waveforms (torch tensors
or numpy arrays of the same length) and returns one (transcript, token count)
row per input. Feature extraction and decoding happen inside the timed call,
mirroring each engine's serving pipeline. All engines run greedy with the same
forced decoder prefix.
"""

import numpy as np


def prompt_ids(tokenizer, language, task):
    """Whisper decoder prefix: SOT, language, task, then no-timestamps."""
    if task != "transcribe":
        raise ValueError("Only the transcribe task is benchmarked")
    start = tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    forced = tokenizer.get_decoder_prompt_ids(language=language, task=task, no_timestamps=True)
    prefix = [start] + [token for _, token in forced]
    if tokenizer.unk_token_id in prefix:
        raise ValueError(f"Missing a Whisper prefix token for language {language!r}")
    return prefix


def strip_tail(ids, stops):
    """Cut generated IDs at the first stop token (padded batches copy stops)."""
    end = next((index for index, token in enumerate(ids) if token in stops), len(ids))
    return ids[:end]


def generated_tail(row, prefix, stops):
    """Strip the forced prefix when Transformers includes it, then cut at the stop.

    Whisper generation returns sequences with or without the forced decoder
    prefix depending on the Transformers version.
    """
    if row[: len(prefix)] == prefix:
        row = row[len(prefix) :]
    return strip_tail(row, stops)


def waveforms_np(rows):
    """Accept torch tensors or numpy arrays; return float32 numpy waveforms."""
    result = []
    for row in rows:
        array = row.numpy() if hasattr(row, "numpy") else np.asarray(row)
        result.append(np.asarray(array, dtype=np.float32).reshape(-1))
    return result


class EoleTranscriber:
    """Run the native AudioPredictor over whole files, batch_size per call."""

    def __init__(
        self,
        path,
        device,
        language,
        task,
        limit,
        batch_size=1,
        flash=False,
        cpu_backend="native",
        prefix=None,
        decode_graph=False,
    ):
        from eole.config.run import PredictConfig
        from eole.inference_engine import InferenceEnginePY

        self.device = device
        self.language = language
        config = PredictConfig(
            model_path=str(path),
            src="unused",
            data_type="audio",
            gpu_ranks=[] if device == "cpu" else [0],
            compute_dtype="fp32" if device == "cpu" else "bf16",
            # FlashAttention applies to both the conv encoder and the decoder.
            # Whisper has Q/V biases but no K bias, so the fused KVQ projection
            # (which expects consistent biases) stays off.
            self_attn_backend="flash" if flash else "pytorch",
            dynamic_shapes=False if flash else None,
            batch_type="sents",
            batch_size=batch_size,
            beam_size=1,
            decode_cuda_graph=decode_graph,
            length_penalty="none",
            max_length=limit + len(prefix) - 1,
            max_length_ratio=0,
            language=language,
            task=task,
            timestamps="none",
            condition_on_previous_text=False,
            fallback_temperatures=[0.0],
            cpu_backend=cpu_backend,
            report_time=False,
            verbose=False,
        )
        self.engine = InferenceEnginePY(config)
        self.predictor = self.engine.predictor
        if getattr(self.predictor, "data_type", None) != "audio":
            self.close()
            raise RuntimeError("The converted model did not select the audio predictor")
        if flash and self.predictor.self_attn_backend != "flash":
            self.close()
            raise RuntimeError("The requested FlashAttention backend is unavailable")

        # This dedicated predictor handles one window per clip, never long-form seeking.
        p = self.predictor
        actual = [*p._decoder_prefix_ids, p.no_timestamps_token_id]
        if actual != prefix:
            self.close()
            raise ValueError(f"Eole decoder prefix {actual} differs from reference {prefix}")
        p._decoder_prefix_ids = actual
        p._sot_sequence = list(actual)
        self.prefix = actual

    def transcribe(self, rows):
        import torch
        from eole.inputters.audio_utils import log_mel_spectrogram

        p = self.predictor
        param = next(p.model.parameters())
        chunks = torch.stack([torch.nn.functional.pad(x, (0, p.chunk_samples - len(x))) for x in rows])
        mel = log_mel_spectrogram(chunks, p._mel_transform, p.n_frames)
        batch = {
            "src": mel.to(param),
            "srclen": torch.full((len(rows),), p.n_frames, dtype=torch.long, device=param.device),
        }
        with torch.no_grad():
            results = p.predict_batch(batch, attn_debug=False)
        outputs = []
        for index in range(len(rows)):
            ids = results["predictions"][index][0].tolist()
            if ids[: len(self.prefix) - 1] != self.prefix[1:]:
                raise ValueError("Decoder did not emit the forced Whisper prefix")
            tokens = strip_tail(ids[len(self.prefix) - 1 :], p._tgt_eos_idx)
            outputs.append((p._decode_token_ids(tokens), len(tokens)))
        return outputs

    def close(self):
        self.engine.terminate()


class HFTranscriber:
    """Reference generation with Transformers, batched over the frozen clips."""

    def __init__(self, path, device, language, task, limit):
        import torch
        from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperForConditionalGeneration

        self.device = device
        self.limit = limit
        self.language = language
        self.features = WhisperFeatureExtractor.from_pretrained(path)
        self.model = (
            WhisperForConditionalGeneration.from_pretrained(
                path, dtype=torch.float32 if device == "cpu" else torch.bfloat16, attn_implementation="sdpa"
            )
            .eval()
            .to(device)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.prefix = prompt_ids(self.tokenizer, language, task)
        self.stops = {self.tokenizer.eos_token_id, self.tokenizer.pad_token_id}

    def transcribe(self, rows):
        arrays = waveforms_np(rows)
        features = self.features(arrays, sampling_rate=16000, return_tensors="pt").input_features
        generate = dict(do_sample=False, num_beams=1, max_new_tokens=self.limit)
        if self.language is not None:
            generate.update(language=self.language, task="transcribe")
        output = self.model.generate(features.to(self.device, self.model.dtype), **generate)
        sequences = output.tolist()
        results = []
        for row in sequences:
            ids = generated_tail(row, self.prefix, self.stops)
            results.append((self.tokenizer.decode(ids, skip_special_tokens=True), len(ids)))
        return results

    def close(self):
        del self.model


class CTranslate2Transcriber:
    """Whisper generation through the raw CTranslate2 model, batched."""

    def __init__(self, path, snapshot, device, language, task, limit):
        import ctranslate2
        from transformers import AutoTokenizer, WhisperFeatureExtractor

        self.limit = limit
        self.features = WhisperFeatureExtractor.from_pretrained(snapshot)
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot)
        self.prompt = prompt_ids(self.tokenizer, language, task)
        cpu = device == "cpu"
        precision = "float32" if cpu else "bfloat16"
        self.model = ctranslate2.models.Whisper(str(path), device="cpu" if cpu else "cuda", compute_type=precision)
        if self.model.compute_type != precision:
            raise RuntimeError(f"Expected {precision}, got {self.model.compute_type}")
        mels = getattr(self.model, "n_mels", None)
        if mels is not None and mels != self.features.feature_size:
            raise RuntimeError(f"Feature extractor has {self.features.feature_size} mels, model expects {mels}")

    def transcribe(self, rows):
        import ctranslate2

        arrays = waveforms_np(rows)
        features = self.features(arrays, sampling_rate=16000, return_tensors="np").input_features
        # CTranslate2 takes the mel as a StorageView; it moves it to the model device.
        features = ctranslate2.StorageView.from_array(features)
        results = self.model.generate(features, [self.prompt] * len(arrays), beam_size=1, max_length=self.limit)
        rows = []
        for result in results:
            ids = list(result.sequences_ids[0])
            rows.append((self.tokenizer.decode(ids, skip_special_tokens=True), len(ids)))
        return rows

    def close(self):
        self.model.unload_model()


class VLLMTranscriber:
    """Offline vLLM transcription with the audio passed as multimodal data."""

    def __init__(self, path, device, language, task, limit):
        if device != "cuda:0":
            raise ValueError("This vLLM benchmark requires one CUDA GPU")
        from transformers import AutoTokenizer

        from vllm import LLM, SamplingParams

        self.limit = limit
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        prompt_ids(self.tokenizer, language, task)  # validates the prefix tokens exist
        if language is not None:
            self.prompt = f"<|startoftranscript|><|{language}|><|transcribe|><|notimestamps|>"
        else:
            self.prompt = "<|startoftranscript|><|notimestamps|>"
        self.model = LLM(
            model=str(path),
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=448,
            max_num_batched_tokens=2048,
            limit_mm_per_prompt={"audio": 1},
            enable_prefix_caching=False,
            gpu_memory_utilization=0.85,
            seed=42,
        )
        self.params = SamplingParams(temperature=0.0, max_tokens=limit, detokenize=False, n=1)
        self.stops = {self.tokenizer.eos_token_id}

    def transcribe(self, rows):
        requests = [
            {"prompt": self.prompt, "multi_modal_data": {"audio": (waveform, 16000)}} for waveform in waveforms_np(rows)
        ]
        outputs = self.model.generate(requests, sampling_params=self.params, use_tqdm=False)
        rows = []
        for output in outputs:
            ids = strip_tail(list(output.outputs[0].token_ids), self.stops)
            rows.append((self.tokenizer.decode(ids, skip_special_tokens=True), len(ids)))
        return rows

    def close(self):
        # The runner exits after one profile, including the vLLM worker process.
        del self.model
