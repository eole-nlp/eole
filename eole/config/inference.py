import torch
from typing import List, Literal
from pydantic import Field, model_validator, field_validator, computed_field

from eole.config.common import RunningConfig, LoRaConfig, QuantizeConfig
from eole.config.config import Config, get_config_dict


def resolve_auto_flag(value, *, auto):
    """Resolve a tri-state inference flag.

    ``None`` means "follow the feature this one depends on", which is what the
    ``auto`` argument carries. Every reader of such a flag must go through this
    helper so that building, fusing, logging and cache keys agree.
    """
    return bool(auto) if value is None else bool(value)


TimestampMode = Literal["none", "segment", "word", "both"]


class DecodingConfig(Config):
    beam_size: int = Field(default=5, description="Beam size.")
    ratio: float = Field(default=-0.0, description="Ratio based beam stop condition.")  # is the minus sign useful here?
    top_k: int = Field(
        default=0,
        description="Set this to -1 to do random sampling from full distribution. "
        "Set this to value k>1 to do random sampling restricted to "
        "the k most likely next tokens. Set this to 1 to use argmax.",
    )
    top_p: float = Field(
        default=0.0,
        description="Probability for top-p/nucleus sampling. "
        "Restrict tokens to the most likely until the cumulated probability "
        "is over p. In range [0,1]. (https://arxiv.org/abs/1904.09751)",
        ge=0.0,
        le=1.0,
    )
    temperature: float = Field(
        default=1.0,
        description="If doing random sampling, divide the logits by this " "before computing softmax during decoding.",
    )
    vocabulary_quantization: Literal["none", "int8", "int4"] = Field(
        default="none", description="Runtime symmetric RTN vocabulary head quantization (CUDA Marlin)."
    )
    vocabulary_quantization_group_size: Literal[32, 64, 128] = Field(
        default=128, description="Group size used by the runtime vocabulary head quantization."
    )

    presence_penalty: float = Field(
        default=0.0, ge=-2.0, le=2.0, description="Generated-token presence penalty for greedy/sampling decoding."
    )
    frequency_penalty: float = Field(
        default=0.0, ge=-2.0, le=2.0, description="Generated-token frequency penalty for greedy/sampling decoding."
    )

    @model_validator(mode="after")
    def validate_token_penalty_search(self):
        if (self.presence_penalty or self.frequency_penalty) and self.beam_size != 1:
            raise ValueError("Presence/frequency penalties require beam_size=1; beam search is unsupported")
        return self

    length_penalty: Literal["avg", "wu", "none"] = Field(default="avg", description="Length penalty to use.")
    alpha: float = Field(default=1.0, description="Length penalty parameter (higher = longer generation)")
    coverage_penalty: Literal["none", "wu", "summary"] = Field(
        default="none",
        description="Coverage penalty to use. Only available in beam search.",
    )
    beta: float = Field(default=-0.0, description="Coverage penalty parameter.")
    stepwise_penalty: bool = Field(
        default=False,
        description="Apply coverage penalty at every decoding step. Helpful for summary penalty.",
    )
    min_length: int = Field(default=0, description="Minimum prediction length.", ge=0)
    max_length: int = Field(default=250, description="Maximum prediction length.")
    max_length_ratio: float = Field(
        default=2,
        description="Maximum prediction length ratio. For European languages, "
        "2 is large enough, for target Asian charageters, "
        "need to increase to 2-3, for special languages (Burmese, Amharic) to 10. "
        "Set to 0 to disable ratio-based length capping.",
        ge=0,
    )
    context_length: int = Field(
        default=0,
        description="Maximum context length (prefill + generated tokens). "
        "Used for KV cache sizing. Set to 0 to auto-compute from max_new_tokens and actual prefill length.",
        ge=0,
    )
    prefill_chunk_size: int = Field(
        default=0,
        description="When > 0, long prompts are split into chunks of this size during prefill "
        "so that KV computations can be cached and reused across requests that share the same "
        "prefix. Has no effect when sliding_window is already set (the sliding window size "
        "is used as the chunk size in that case). Set to 0 to disable chunked prefill; scheduled "
        "decoders that need chunks fall back to their own default.",
        ge=0,
    )
    prefill_cache_size: int = Field(
        default=0,
        description="Maximum number of chunk-prefix entries kept in the prefill KV cache. "
        "Each entry stores the hidden-state output and per-layer KV tensors for one chunk "
        "of tokens on CPU.  Set to 0 to disable the cache (chunked prefill will still split "
        "the prompt but will not reuse results across requests).",
        ge=0,
    )
    block_ngram_repeat: int = Field(default=0, description="Block repetition of ngrams during decoding.")
    ignore_when_blocking: List[str] = Field(
        default=[],
        description="Ignore these strings when blocking repeats. " "You want to block sentence delimiters.",
    )
    replace_unk: bool = Field(
        default=False,
        description="Replace the generated UNK tokens with the source token "
        "that had the highest attention weight. If phrase_table is provided, "
        "it will lok up the identified source token and give the "
        "corresponding target token. If it is not provided "
        "(or the identified source token does not exist in the table), "
        "then it will copy the source token.",
    )  # deprecated?
    ban_unk_token: bool = Field(
        default=False,
        description="Prevent unk token generation by setting unk probability to 0.",
    )
    phrase_table: str = Field(
        default="",
        description="If phrase_table is provided (with replace_unk), it will look up "
        "the identified source token and give the corresponding target token.",
    )  # deprecated?
    n_best: int = Field(default=1, description="Output the n_best decoded sentences.")
    # added while testing, might be put elsewhere
    dump_beam: str = Field(
        default="", description="File to dump beam information to."
    )  # not sure it's still working/useful
    verbose: bool = Field(default=False, description="Print scores and predictions for each input.")
    with_score: bool = Field(default=False, description="Add a tab separated score to each output.")
    # Audio settings
    vad_mode: Literal["none", "chunk_skip", "segment"] = Field(
        default="none",
        description="Disable voice activity detection, skip silent windows or decode detected speech spans.",
    )
    transcript_mode: Literal["verbatim", "clean"] = Field(
        default="verbatim",
        description="Cohere Transcribe 2: retain fillers and repetitions or produce a clean transcript.",
    )
    refine_word_timestamps: bool = Field(
        default=True,
        description="Cohere Transcribe 2: refine CTC word times with the learned boundary head. "
        "Disable for coarser CTC-only timings.",
    )
    timestamps: TimestampMode = Field(
        default="none",
        description="Audio output: 'none' for text, 'segment' or 'word' for timed JSON arrays, "
        "'both' for text, segments, words and timing metadata. Word timing requires alignment support.",
    )
    language: str | None = Field(
        default=None,
        description="Audio models only. Language code (e.g. 'en', 'fr'). "
        "Inserts the language token into the decoder prefix.",
    )
    task: Literal["transcribe", "translate"] | None = Field(
        default=None,
        description="Audio models only. 'transcribe' for same-language, " "'translate' for translation to English.",
    )
    initial_prompt: str | None = Field(
        default=None,
        description="Audio models only. Text prompt to condition decoder "
        "output style and vocabulary. Prepended as previous context.",
    )
    condition_on_previous_text: bool = Field(
        default=False,
        description="Audio models only. Feed previous chunk's decoded text " "as decoder prompt for the next chunk.",
    )
    fallback_temperatures: List[float] = Field(
        default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        description="Audio models only. Temperature cascade for decoding fallback. "
        "First temperature uses beam search; subsequent use sampling. "
        "Set to [0.0] to disable fallback.",
    )
    compression_ratio_threshold: float = Field(
        default=2.4,
        description="Audio models only. If gzip compression ratio of decoded "
        "text exceeds this, retry at next fallback temperature.",
    )
    logprob_threshold: float = Field(
        default=-1.0,
        description="Audio models only. If average log probability per token "
        "is below this, retry at next fallback temperature.",
    )
    no_speech_threshold: float = Field(
        default=0.6,
        description="Audio models only. Low avg_logprob only triggers fallback "
        "when no_speech_prob is also below this threshold.",
        ge=0.0,
        le=1.0,
    )
    estim_only: bool = Field(default=False, description="Process the input to estimator only (no decoder).")
    attn_debug: bool = Field(default=False, description="Print best attn for each word.")
    align_debug: bool = Field(default=False, description="Print best align for each word.")


# in legacy opts, decoding config is separated (probably to be used elsewhere)
class InferenceConfig(RunningConfig, DecodingConfig, LoRaConfig, QuantizeConfig):

    model_config = get_config_dict()
    model_config["arbitrary_types_allowed"] = True  # to allow torch.dtype

    @model_validator(mode="before")
    @classmethod
    def _drop_legacy_token_feedback(cls, values):
        # Older inference YAML files may still include the retired setting.
        if isinstance(values, dict) and "defer_token_feedback" in values:
            values = {**values}
            del values["defer_token_feedback"]
        return values

    kv_cache_dtype: Literal["native", "fp8_e4m3"] = Field(
        default="native", description="Target attention KV cache dtype for fixed-shape CUDA inference."
    )
    kv_cache_scales: list[list[float] | None] | None = Field(
        default=None, description="Optional calibrated [K, V] scale pair for each decoder layer."
    )

    cpu_backend: Literal["native", "onednn"] = Field(
        default="native",
        description="Linear projections for CPU inference. onednn requires FP32 and a system oneDNN shared library.",
    )

    fp8_backend: Literal["native", "marlin"] = Field(
        default="native",
        description="FP8 projections in mixed compressed checkpoints: native W8A8 or "
        "Marlin W8A16 (requires rebuilt Eole kernels; activations remain FP16/BF16).",
    )

    dense_quantization: Literal["none", "int8", "w8a8"] = Field(
        default="none",
        description="Runtime INT8 group-32 decoder attention/MLP projections (single-GPU CUDA Marlin). "
        "w8a8 also quantizes activations dynamically. Preserves existing quantized weights, "
        "routed experts, routers, controls and normalization.",
    )

    moe_expert_backend: Literal["resident", "hybrid_int8", "adaptive", "hybrid_gptq"] = Field(
        default="resident",
        description="Expert executor: resident GPU, fixed hybrid_int8, or adaptive INT4/INT8 CPU/GPU cache.",
    )
    block_float_expert_backend: Literal["weight_only", "native_fp4"] = Field(
        default="weight_only",
        description="Resident looped expert arithmetic: native_fp4 uses W4A4 on SM120/121 NVFP4 experts.",
    )
    extended_decode_cuda_graph: bool | None = Field(
        default=None, description="Replay fixed-context CUDA indexed decode. Auto-enable on eligible decoders."
    )
    mapped_ngram_host_memory: bool = Field(
        default=False,
        description="Read n-gram rows directly from pinned host RAM during extended CUDA graph decode. "
        "Pins the table in system RAM without moving it into VRAM.",
    )
    extended_greedy_cuda_graph: bool = Field(
        default=True,
        description="Capture vocabulary scoring and token selection for unconstrained extended greedy decode.",
    )
    nvfp4_expert_backend: Literal["auto", "native", "weight_only"] = Field(
        default="auto", description="Packed ModelOpt experts: auto uses grouped W4A16 for eligible graph decode."
    )
    nvfp4_prefill_arithmetic: Literal["w4a16", "w4a4"] = Field(
        default="w4a16",
        description="Arithmetic for grouped short NVFP4 prefill. W4A4 uses native tensor cores on Blackwell.",
    )
    nvfp4_prefill_max_tokens: int = Field(
        default=0,
        ge=0,
        le=1024,
        description="Use grouped NVFP4 experts for short multi-token forwards, including prefill, up to this cap. "
        "Zero preserves the existing multi-token path.",
    )
    moe_gpu_experts: int = Field(
        default=16,
        ge=0,
        description="GPU experts per layer for hybrid_int8, or cache slots per layer for adaptive execution.",
    )

    moe_expert_cache_policy: Literal["fixed", "frequency"] = Field(
        default="frequency", description="Adaptive expert cache admission policy; routing itself is unchanged."
    )
    moe_expert_cache_interval: int = Field(default=32, ge=1, description="Calls between frequency-cache updates.")
    moe_expert_cache_swaps: int = Field(default=4, ge=1, description="Maximum expert admissions per update.")
    moe_expert_cache_dir: str | None = Field(
        default=None, description="Directory for temporary memory-mapped Marlin expert backing files."
    )
    moe_expert_cuda_graph: bool = Field(
        default=True,
        description="Capture supported hybrid single-token GPU stages, including adaptive expert projections.",
    )

    report_align: bool = Field(default=False, description="Report alignment for each translation.")
    gold_align: bool = Field(
        default=False,
        description="Report alignment between source and gold target. "
        "Useful to test the performance of learnt alignments.",
    )
    report_time: bool = Field(default=False, description="Report some translation time metrics.")
    self_speculative_decoding: bool = Field(
        default=False,
        description="Draft greedy MTP tokens and verify them in one pass during greedy or sampled inference.",
    )
    self_speculative_num_tokens: int = Field(
        default=1,
        ge=1,
        description="Maximum tokens to draft per self-speculative verification pass.",
    )
    relative_attention_backend: Literal["default", "fused"] = Field(
        default="fused",
        description="Use fused single-token relative attention for looped decoding on Blackwell.",
    )
    dspark: bool = Field(default=False, description="Enable the model's bundled DSpark drafter for greedy decoding.")
    dflash2_model: str | None = Field(
        default=None,
        description="Local HF-format DFlash2 drafter. Requires single-GPU batch-one greedy decoding.",
    )
    dflash2_quantization: Literal["none", "int8"] = Field(
        default="none",
        description="Runtime INT8 group-32 DFlash2 projections; independent of vocabulary head quantization.",
    )
    speculative_verifier_cache: str = Field(
        default="auto",
        description="Local compiled MTP verifier cache for single-GPU compile mode 0. "
        "'auto' uses EOLE_VERIFIER_CACHE_DIR or ~/.cache/eole/verifiers; an empty string disables persistence. "
        "Only locally generated, trusted executable caches may be used.",
    )
    fuse_gated_residual: bool = Field(
        default=True,
        description="Use fused gated residual kernels for single-token CUDA inference. "
        "Floating-point rounding can change generated tokens.",
    )
    fuse_kvq: bool | None = Field(
        default=None, description="Fuse K/V/Q and compatible GDN projections. Auto-enable for fixed indexed graphs."
    )
    fuse_gate: bool | None = Field(
        default=None, description="Fuse MLP gate and up projections. Auto-enable for fixed indexed graphs."
    )
    fuse_decode_gemv: bool | None = Field(
        default=None,
        description="Route single-row bf16 decode projections through the Triton GEMV. "
        "Auto-enable for fixed indexed graphs; multi-row and training calls keep cuBLAS.",
    )
    profile: bool = Field(default=False, description="Report pytorch profiling stats.")
    batch_size: int = Field(default=30, description="Batch size.")
    dynamic_shapes: bool | None = Field(default=None, description="Use batch_size / Cache length static or Dynamic")
    batch_type: Literal["sents", "tokens"] = Field(default="sents", description="Batch grouping for batch size.")
    avg_raw_probs: bool = Field(
        default=False,
        description="If set, during ensembling scores from different models will be combined "
        "by averaging their raw probabilities and then taking the log. "
        "Otherwise, the log probabilities will be averaged directly. "
        "Necessary for models whose output layers can assign zero probability.",
    )
    data_type: str | None = Field(
        default="text",
        description="Kind of data the model consumes: ``text`` or ``audio``.",
    )
    chat_template: str | dict[str, str] | None = Field(
        default=None,
        description="Chat template recorded by the conversion step, used to normalize messages for chat requests.",
    )

    @field_validator("chat_template", mode="before")
    @classmethod
    def validate_chat_template(cls, value):
        from eole.utils.chat_template import normalize_chat_template

        return normalize_chat_template(value)

    optional_eos: List[str] | None = Field(
        default=[],
        description="Optional EOS tokens that stop generation, e.g. ``<|eot_id|>`` for Llama 3.",
    )

    def get_model_path(self):
        return self.model_path[0]

    @field_validator("model_path")
    @classmethod
    def _validate_model_path(cls, v: str | List[str]) -> List[str]:
        if isinstance(v, str):
            v = [v]
        return v

    @model_validator(mode="after")
    def _validate_running_config(self):
        # super()._validate_running_config()
        if self.gold_align:
            if not self.report_align:
                raise ValueError("-report_align should be enabled with -gold_align")
            if self.replace_unk:
                raise ValueError("-replace_unk option can not be used with -gold_align enabled")
            if not self.tgt:
                raise ValueError("-tgt should be specified with -gold_align")
        # originally in validate_translate_opts_dynamic, not sure why
        # self.__dict__["share_vocab"] = False
        if self.compute_dtype == torch.int8 and self.gpu >= 0:
            raise ValueError("Dynamic 8-bit quantization is not supported on GPU")
        return self

    @computed_field
    @property
    def storage_dtype(self) -> torch.dtype:
        """
        Deduce which dtype to use for main model parameters.
        """
        if self.compute_dtype == torch.int8:
            return torch.float32
        return self.compute_dtype
