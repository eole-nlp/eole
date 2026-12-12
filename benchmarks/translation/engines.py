"""Optional translation backends, imported only by their own benchmark process."""

from recipes.translategemma.translate import continuation, stop_ids


class CTranslate2Translator:
    def __init__(self, path, tokenizer, limit, device):
        import ctranslate2

        self.tokenizer = tokenizer
        self.limit = limit
        self.stops = stop_ids(tokenizer)
        cpu = device == "cpu"
        precision = "float32" if cpu else "bfloat16"
        self.model = ctranslate2.Generator(
            str(path), device="cpu" if cpu else "cuda", device_index=0, compute_type=precision
        )
        if self.model.compute_type != precision:
            raise RuntimeError(f"Expected {precision}, got {self.model.compute_type}")

    def generate(self, rows):
        tokens = [self.tokenizer.convert_ids_to_tokens(ids) for ids in rows]
        result = self.model.generate_batch(
            tokens,
            beam_size=1,
            sampling_topk=1,
            include_prompt_in_result=False,
            end_token=self.stops,
            return_end_token=False,
            min_length=0,
            max_length=self.limit,
        )
        return [list(row.sequences_ids[0]) for row in result]

    def close(self):
        self.model.unload_model()


class VLLMTranslator:
    """Offline, synchronous token generation with no cross-request prefix reuse."""

    def __init__(self, path, tokenizer, limit, device):
        if device != "cuda:0":
            raise ValueError("This vLLM benchmark requires one CUDA GPU")
        from vllm import LLM, SamplingParams

        self.stops = stop_ids(tokenizer)
        self.model = LLM(
            model=str(path),
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=4096,
            generation_config="vllm",
            enable_prefix_caching=False,
            language_model_only=True,
            gpu_memory_utilization=0.85,
            seed=42,
        )
        self.params = SamplingParams(
            temperature=0.0, max_tokens=limit, stop_token_ids=self.stops, detokenize=False, n=1
        )

    def generate(self, rows):
        requests = [{"prompt_token_ids": ids} for ids in rows]
        outputs = self.model.generate(requests, sampling_params=self.params, use_tqdm=False)
        return [continuation(list(row.outputs[0].token_ids), self.stops) for row in outputs]

    def close(self):
        # The runner exits after one profile, including the vLLM worker process.
        del self.model
