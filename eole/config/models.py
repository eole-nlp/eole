import ast
from typing import Dict, Union, Literal, Any, Annotated, List, ClassVar
from pydantic import (
    Field,
    field_validator,
    model_validator,
    computed_field,
    TypeAdapter,
)

import eole
from eole.constants import PositionEncodingType, ActivationFunction, ModelType
from eole.config.config import Config


class EmbeddingsConfig(Config):
    embedding_type: Literal["standard", "roberta"] = Field(default="standard", description="Embedding block type.")
    src_word_vec_size: int = Field(default=512, description="Word embedding size for src.")
    tgt_word_vec_size: int = Field(default=512, description="Word embedding size for tgt.")
    word_vec_size: int = Field(default=-1, description="Word embedding size for src and tgt.")
    # Freeze word vectors
    freeze_word_vecs_enc: bool = Field(default=False, description="Freeze word embeddings on the encoder side.")
    freeze_word_vecs_dec: bool = Field(default=False, description="Freeze word embeddings on the decoder side.")
    position_encoding: bool = Field(
        default=False,
        description="Absolute position encoding, see position_encoding_type. " "Necessary for non-RNN style models.",
    )
    position_encoding_type: PositionEncodingType | None = Field(
        default=PositionEncodingType.SinusoidalInterleaved,
        description="Type of positional encoding.",
    )
    n_positions: int | None = Field(
        default=None,
        description="Two cases"
        "Case 1: Absolute number of positions to learn "
        "position embeddings on (position_encoding_type: Learned)"
        "Case 2: Max Relative Positions"
        "In the case of position_encoding_type: Relative",
    )
    position_shift: int | None = Field(
        default=0,
        description="Positions IDS shift before making position embed " "dirty patch to cover for xlm-roberta-xl",
    )
    normalize: bool | None = Field(
        default=False,
        description="Enable embeddings scaling. "
        "Not always necessary, but useful for some model compatibility, e.g. gemma. "
        "https://datascience.stackexchange.com/a/87909",
    )
    embedding_layer_norm: bool = Field(
        default=False,
        description="Apply LayerNorm in embedding block (RoBERTa/XLM-R style).",
    )
    token_type_vocab_size: int = Field(
        default=0,
        description=(
            "Token type vocabulary size for RoBERTa-style embedding block. "
            "Values below 1 are treated as 1, matching all-zero token type ids."
        ),
    )

    @model_validator(mode="after")
    def validate_embeddings(self):
        if self.position_encoding_type in [
            PositionEncodingType.Learned,
            PositionEncodingType.Relative,
        ]:
            if self.n_positions is None:
                raise ValueError(
                    "n_positions must be set if position_encoding_type "
                    f"is {PositionEncodingType.Learned} or {PositionEncodingType.Relative}"
                )
        elif self.position_encoding_type in [
            PositionEncodingType.SinusoidalInterleaved,
            PositionEncodingType.SinusoidalConcat,
        ]:
            if self.normalize:
                raise ValueError("embeddings normalization is already handled in PositionalEncoding")
        return self


class EncoderConfig(Config):
    """Abstract class for all encoders"""

    encoder_type: str | None = Field(default="rnn", description="Type of encoder layer(s) to use.")
    layers: int = Field(default=2, description="Number of layers in the encoder.")
    hidden_size: int = Field(default=512, description="Size of encoder hidden states.")

    # This field should be set at EmbeddingsConfig level but will be copied here for cases
    # where input size to the rnn is different to the hidden size
    src_word_vec_size: int = Field(default=512, description="Word embedding size for src.")

    @property
    def data_type(self) -> str:
        return "text"


class DecoderConfig(Config):
    """Abstract class for all decoders"""

    decoder_type: str | None = Field(default="rnn", description="Type of decoder layer(s) to use.")
    layers: int = Field(default=2, description="Number of layers in the decoder.")
    hidden_size: int = Field(default=512, description="Size of decoder hidden states.")

    # This field should be set at EmbeddingsConfig level but will be copied here for cases
    # where input size to the rnn is different to the hidden size
    tgt_word_vec_size: int = Field(default=512, description="Word embedding size for tgt.")
    coverage_attn: bool = Field(default=False, description="Train a coverage attention layer.")
    with_cross_attn: bool = Field(default=False, description="Decoder uses cross-attention with encoder outputs.")
    lambda_coverage: float = Field(default=0.0, description="Lambda value for coverage loss of See et al (2017)")
    global_attention: Literal["dot", "general", "mlp", None] = Field(
        default="general",
        description="The attention type to use. (Luong=general, Bahdanau=MLP)",
    )
    global_attention_function: Literal["softmax", "sparsemax"] = Field(
        default="softmax", description="Global attention function to use."
    )


class RnnConfig(Config):
    """Just to facilitate testing discriminator stuff."""

    bridge: bool = Field(
        default=False,
        description="Have an additional layer between the last encoder state "
        "and the first decoder state (RNN specific).",
    )
    rnn_type: Literal["LSTM", "GRU"] = Field(
        default="LSTM", description="The gate type to use in the RNNs."
    )  # this should be homogenized with available encoder classes (use some registry? or at least a clean Enum somewhere) # noqa: E501


class RnnEncoderConfig(RnnConfig, EncoderConfig):
    encoder_type: Literal["rnn", "brnn"] = Field(
        default="rnn", description="RNN encoder direction: ``rnn`` or ``brnn`` (bidirectional)."
    )


class RnnDecoderConfig(RnnConfig, DecoderConfig):
    decoder_type: Literal["rnn"] = Field(
        default="rnn", description="Decoder layer type. Pins this config to the ``rnn`` decoder."
    )
    context_gate: Literal["source", "target", "both", None] = Field(
        default=None, description="Type of context gate to use."
    )
    bidirectional_encoder: bool | None = Field(
        default=False,
        description="Set when the encoder is bidirectional, so the decoder merges its two directions.",
    )


class CnnConfig(Config):
    cnn_kernel_width: int = Field(
        default=3,
        description="Size of windows in the cnn, the kernel_size is " "(cnn_kernel_width, 1) in convolution layers.",
    )


class CnnEncoderConfig(CnnConfig, EncoderConfig):
    encoder_type: Literal["cnn"] = Field(
        default="cnn", description="Encoder layer type. Pins this config to the ``cnn`` encoder."
    )


class CnnDecoderConfig(CnnConfig, DecoderConfig):
    decoder_type: Literal["cnn"] = Field(
        default="cnn", description="Decoder layer type. Pins this config to the ``cnn`` decoder."
    )


class MeanEncoderConfig(EncoderConfig):
    encoder_type: Literal["mean"] = Field(
        default="mean", description="Encoder layer type. Pins this config to the ``mean`` encoder."
    )


class RotaryPositionConfig(Config):
    """
    Configuration for rotary position embeddings used in transformer models.
    """

    rotary_interleave: bool = Field(
        default=True,
        description="Interleave the head dimensions when rotary embeddings are applied. "
        "Otherwise the head dimensions are sliced in half. "
        "(True= Llama from Meta (original), "
        "False= used by all HuggingFace models)",
    )
    rotary_theta: int = Field(
        default=10000,
        description="Rotary theta base length, 1e4 for Llama2.Mistral, 1e6 for Mixtral",
    )
    rotary_dim: int = Field(
        default=0,
        description="Rotary dim when model requires it to be different to head dim.",
    )
    scaling_type: str | None = Field(
        default=None,
        description="Specifies the type of RoPE scaling to be applied, if any.",
    )
    alpha: float | None = Field(None, description="alpha factor by which to scale rope theta.")
    xdrope_section: List[int] | None = Field(None, description="Sections for XDRope mappings")
    scaling_factor: float | None = Field(default=8.0, description="Factor by which to scale RoPE embeddings.")
    low_freq_factor: float | None = Field(
        default=1.0,
        description="Scaling factor applied to the lower frequency components of RoPE.",
    )
    high_freq_factor: float | None = Field(
        default=4.0,
        description="Scaling factor applied to the higher frequency components of RoPE.",
    )
    original_max_position_embeddings: int | None = Field(
        default=8192,
        description="Original maximum position embeddings for RoPE scaling.",
    )
    rotary_theta_local: int = Field(
        default=10000,
        description="Rotary theta base length for local rotary layers",
    )
    interleave_local: int = Field(
        default=0,
        description="Local rotary layers each 1/N layers",
    )
    tmax_index: int = Field(
        default=0,
        description="tmax indexing, 0 for all cases except gemma 3 = 1",
    )
    rotary_dim_global: int = Field(
        default=0,
        description="Rotary dimension for global (full_attention) layers when different from rotary_dim. "
        "Used by Gemma4 where full_attention layers use a smaller rotary dimension "
        "(partial_rotary_factor * global_head_dim). 0 means use rotary_dim or dim_per_head.",
    )
    partial_rotary_factor: float = Field(
        default=0.0,
        description="Fraction of global_head_dim used for rotation in 'proportional' RoPE (Gemma4 full_attention). "
        "When > 0, the inv_freq is computed with global_head_dim as denominator and zero-padded so that "
        "cos/sin covers all global_head_dim dimensions (zero-freq dims get identity rotation). "
        "0.0 means standard full rotation (no partial rotation).",
    )
    multidimensional_rope: bool = Field(
        default=False,
        description="Use multidimensional RoPE application matching HF's apply_multidimensional_rope "
        "(Gemma4 vision encoder). Splits the head into spatial chunks and applies rotate_half "
        "within each chunk, rather than pairing first-half/second-half as standard RoPE does.",
    )


class TransformerConfig(Config):
    """
    This base TransformerConfig class regroups parameters than can
    both be set at model level or either encoder/decoder level.
    BaseModelConfig._override_values validator overrides
    encoder/decoder values with model values if relevant.
    """

    max_position_embeddings: int = Field(
        default=8192,
        description="Model's maximum position embeddings (designed training capacity). "
        "At inference the user may set context_length ≤ max_position_embeddings to reduce "
        "KV-cache and RoPE table size; setting context_length > max_position_embeddings raises an error. "
        "For 'dynamic' NTK scaling without an explicit alpha, the scaling factor is derived from "
        "context_length / original_max_position_embeddings at init time (torch.compile-compatible).",
    )
    sliding_window: int = Field(default=0, description="Sliding window for transformer self-attention.")
    heads: int = Field(default=8, description="Number of heads for transformer self-attention.")
    transformer_ff: int = Field(default=2048, description="Size of hidden transformer feed-forward.")
    moe_transformer_ff: int | None = Field(default=None, description="Size of hidden moe transformer feed-forward.")
    relative_positions_buckets: int = Field(
        default=0,
        description="Enable relative position bias "
        "(https://github.com/google-research/text-to-text-transfer-transformer).",
    )
    mlp_activation_fn: ActivationFunction = Field(
        default=ActivationFunction.relu,
        description="The activation function to use in MLP layer.",
    )
    layer_norm: Literal["standard", "standardFP32", "rms", "gemma-rms"] = Field(
        default="standard",
        description="Type of layer normalization in transformer architecture.",
    )
    norm_eps: float = Field(default=1e-5, description="Layer norm epsilon.")
    shared_layer_norm: bool = Field(
        default=False,
        description="Use a shared layer_norm in parallel residual attention. "
        "Note: must be True for Falcon 7B, False for Falcon 40B, "
        "same for GPT-J and GPT-NeoX models.",
    )
    ffn_layernorm: bool = Field(
        default=False,
        description="Add pre/post_feedforward_layernorm around MLP forward. " "Note: introduced for gemma2 support.",
    )
    add_qkvbias: bool = Field(
        default=False,
        description="Add bias to nn.Linear of Query/Key/Value in MHA. "
        "Note: this will add bias to output projection layer too by default. "
        "Can be disabled with `add_final_linear_bias`.",
    )
    add_key_bias: bool | None = Field(
        default=None,
        description="Add bias to Key projection in MHA. "
        "Defaults to add_qkvbias when not set. "
        "Set to False for models like Whisper where K has no bias.",
    )
    query_norm: bool = Field(default=False, description="Apply a LayerNorm to queries before RoPE.")
    key_norm: bool = Field(default=False, description="Apply a LayerNorm to keys before RoPE.")
    value_norm: bool = Field(default=False, description="Apply a scale-free RMSNorm to values.")
    qk_norm_post_rope: bool = Field(
        default=False, description="Apply the query and key norms after RoPE instead of before it."
    )
    add_final_linear_bias: bool = Field(default=False, description="Add bias to nn.Linear of final_linear in MHA.")
    heads_kv: int | None = Field(
        default=None,
        description="Number of heads for KV. heads_kv=heads if None, else number of heads for KV" "(e.g. Falcon 40B)",
    )
    head_dim: int | None = Field(
        default=None,
        description="Head dimension when this needs to be different vs hidden_size // heads",
    )
    attention_softcap: float | None = Field(
        default=None,
        gt=0,
        description="Cap attention logits with a scaled tanh before softmax. Leave unset to disable capping.",
    )
    attn_scaling: float | None = Field(
        default=None,
        description="Attention scaling factor, when None uses 1/sqrt(head_dim) by default",
    )
    add_ffnbias: bool = Field(default=False, description="Add bias to nn.Linear of MLP FFN.")
    parallel_residual: bool = Field(
        default=False,
        description="Use parallel residual in decoder layer. " "Note: this is used by GPT-J / Falcon Architecture.",
    )
    num_experts: int = Field(default=0, description="Number of experts for MoE models.")
    num_shared_experts: int = Field(default=0, description="Number of shared experts for MoE models (DeepSeekv2).")
    shared_expert_gate: bool = Field(
        default=False,
        description="Apply sigmoid-gated shared expert output (Qwen3.5 MoE style). "
        "When True, a linear gate is applied: output += sigmoid(gate(x)) * shared_expert(x).",
    )
    first_k_dense_replace: int = Field(default=0, description="Number of layers using Dense instead of MoE")
    num_experts_per_tok: int = Field(default=2, description="Number of experts per token.")
    moe_softmax_after: bool = Field(default=False, description="Usually softmax is before topk, Mixtral does it after.")
    moe_renormalize: bool = Field(default=False, description="Qwen renormalize expert weights after softmax.")
    q_gating: bool = Field(
        default=False,
        description="Enable gated query in attention (Qwen3.5 style). "
        "Q projection has doubled output size; output is multiplied by sigmoid(gate).",
    )
    # These fields are set at EmbeddingsConfig level but will be copied here to be accessible in MHA
    position_encoding_type: PositionEncodingType | None = Field(
        default=PositionEncodingType.SinusoidalInterleaved,
        description="Type of positional encoding.",
    )
    interpolate_mode: str | None = Field(
        default=None,
        description=(
            "Interpolation mode for position embeddings. "
            "If None: position_embeddings is a lookup table based on n_positions. "
            "If string (e.g., 'bilinear'): position_embedding is a learned grid using interpolation."
            " (see Vision.py encoder)"
        ),
    )
    n_positions: int | None = Field(
        default=None,
        description="Two cases"
        "Case 1: Absolute number of positions to learn "
        "position embeddings on (position_encoding_type: Learned)"
        "Case 2: Max Relative Positions"
        "In the case of position_encoding_type: Relative",
    )
    rope_config: RotaryPositionConfig | None = Field(default=None, description="Rotary position config, if relevant.")

    @model_validator(mode="after")
    def _validate_transformer_config(self):

        if self.position_encoding_type == PositionEncodingType.Rotary:
            if self.rope_config is None:
                self.rope_config = RotaryPositionConfig()

        if self.add_qkvbias and "add_final_linear_bias" not in self.model_fields_set:
            self.update(add_final_linear_bias=True)
        return self

    @computed_field
    @property
    def dim_per_head(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        else:
            return self.hidden_size // self.heads


# could eole.encoders.TransformerEncoder class inherit from this? (it seems not unfortunately)
class TransformerEncoderConfig(TransformerConfig, EncoderConfig):
    layer_types: list[Literal["sliding_attention", "full_attention"]] | None = Field(
        default=None,
        description="Attention pattern for each encoder layer in order, using sliding_attention or full_attention.",
    )
    centered_window: bool = Field(
        default=False,
        description="Use sliding_window as the full centered window width. The default uses it as a radius.",
    )
    encoder_type: Literal["transformer"] = Field(
        default="transformer",
        description="Encoder layer type. Pins this config to the ``transformer`` encoder.",
    )
    encoder_layer_style: Literal["standard", "postnorm", "roberta"] = Field(
        default="standard",
        description="Encoder layer style: standard pre-norm or post-norm (RoBERTa/XLM-R).",
    )
    final_encoder_layer_norm: bool = Field(
        default=True,
        description="Apply final encoder LayerNorm after all layers.",
    )

    @model_validator(mode="after")
    def _validate_encoder_layer_types(self):
        if self.layer_types is not None and len(self.layer_types) != self.layers:
            raise ValueError("layer_types must contain one entry per encoder layer")
        return self


class DSparkConfig(Config):
    hidden_size: int = Field(description="Width of the drafter's attention, MLP and norm layers.")
    layers: int = Field(description="Number of drafter transformer layers.")
    heads: int = Field(description="Query heads of the drafter's self-attention.")
    kv_heads: int = Field(description="Key/value heads of the drafter's self-attention (queries are repeated).")
    head_dim: int = Field(description="Width of one drafter attention head.")
    intermediate_size: int = Field(description="Intermediate width of the drafter's gated MLP layers.")
    norm_eps: float = Field(description="Epsilon of the drafter's RMS normalization.")
    rope_theta: float = Field(description="RoPE base used by the drafter's rotary embeddings.")
    local_layers: list[int] = Field(description="Drafter layer indices whose KV cache is truncated to a window.")
    sliding_window: int = Field(description="Window length kept in the KV cache of the local drafter layers.")
    block_size: int = Field(
        ge=2, description="Draft block length: the anchor plus ``block_size - 1`` masked positions."
    )
    markov_rank: int = Field(description="Rank of the Markov draft head's recurrent state.")
    target_visits: list[int] = Field(
        description="Target layer visits whose hidden states are mixed into the draft context."
    )


class LoopedDecoderConfig(Config):
    """Parameters for shared decoder layers with cross-pass residual messages."""

    core_start: int = Field(gt=0, description="First layer of the shared core that is executed repeatedly.")
    core_end: int = Field(gt=0, description="End (exclusive) of the repeatedly executed shared core.")
    passes: int = Field(ge=2, description="How many times the shared core is executed.")
    gate_rank: int = Field(gt=0, description="Bottleneck rank of the cross-pass forget/gain gates.")
    residual_block_size: int = Field(gt=0, description="Layer stride at which a new residual block starts.")
    convolution_width: int = Field(
        ge=2, description="Kernel width of the short convolutions on KV, attention and MoE output."
    )
    relative_dim: int = Field(gt=0, description="Width of the per-head relative-position queries.")
    relative_extent: int = Field(gt=0, description="Number of relative-distance buckets on global-attention layers.")
    query_clip: float = Field(gt=0, description="Norm clip threshold for attention queries and keys.")
    relative_clip: float = Field(gt=0, description="Norm clip threshold for the relative-position queries.")
    log_scale_floor: int = Field(gt=0, description="Token count below which log position scaling stays at 1.")
    log_scale_alpha: float = Field(ge=0, description="Slope of the log token-position scaling on global layers.")
    expert_formats: list[Literal["nvfp4", "mxfp8"]] = Field(
        description="Per-layer MoE expert weight format (``nvfp4`` or ``mxfp8``)."
    )
    route_scale: float = Field(gt=0, description="Multiplier on routed expert weights after score renormalization.")
    gate_softcap: float = Field(gt=0, description="Tanh saturation cap on expert gate pre-activations.")
    up_softcap: float = Field(gt=0, description="Tanh saturation cap on expert up pre-activations.")
    logit_softcap: float = Field(gt=0, description="Cap applied to the output logits as ``cap * tanh(logits / cap)``.")
    output_vocab_size: int = Field(
        gt=0, description="Vocabulary size kept by the softcapped output head; the rest is masked."
    )
    dspark: DSparkConfig | None = Field(default=None, description="DSpark drafter config bundled with the checkpoint.")


class GatedResidualConfig(Config):
    streams: int = Field(ge=2, description="Number of parallel residual streams carried through the layers.")
    rank: int = Field(gt=0, description="Bottleneck rank of the mix-down and mix-up residual gates.")


class IndexedAttentionConfig(Config):
    group_size: int = Field(gt=0, description="Keys per group averaged into one indexed key entry.")
    token_budget: int = Field(gt=0, description="Key budget, divided by ``group_size`` to get the kept group count.")
    heads: int = Field(gt=0, description="Query heads of the drafter's self-attention.")
    head_dim: int = Field(gt=0, description="Width of one drafter attention head.")


class NgramEmbeddingConfig(Config):
    layers: List[int] = Field(description="Number of drafter transformer layers.")
    order: int = Field(ge=2, description="N-gram order: how many preceding tokens are hashed per lookup.")
    heads_per_order: int = Field(gt=0, description="Hash heads per preceding-token shift.")
    embedding_dim: int = Field(gt=0, description="Total n-gram embedding width, split evenly across hash heads.")
    shards: int = Field(gt=0, description="Number of host-resident table shards holding the embeddings.")
    conv_kernel_size: int = Field(gt=0, description="Kernel width of the depthwise convolution over n-gram features.")
    eos_id: int = Field(ge=0, description="Token id that pads the n-gram history when no token precedes.")


class TransformerDecoderConfig(TransformerConfig, DecoderConfig):
    decoder_type: Literal["transformer"] = Field(
        default="transformer", description="Decoder layer type. Pins this config to the ``transformer`` decoder."
    )
    cross_attn_heads_kv: int | None = Field(
        default=None, gt=0, description="Number of cross-attention KV heads, if different from self-attention."
    )
    layer_loop: LoopedDecoderConfig | None = Field(
        None, description="Enable the looped shared-layer stack with cross-pass gates."
    )
    gated_residual: GatedResidualConfig | None = Field(
        None, description="Replace plain residual additions with gated multi-stream residuals."
    )
    indexed_attention: IndexedAttentionConfig | None = Field(
        None, description="Add a grouped-key indexer that selects the keys of self-attention."
    )
    ngram_embedding: NgramEmbeddingConfig | None = Field(
        None, description="Inject hash n-gram embeddings in the chosen layers."
    )

    aan_useffn: bool = Field(default=False, description="Turn on the FFN layer in the AAN decoder.")
    # some guided alignment specific opts were omitted here (put back for backcompat)
    alignment_layer: int = Field(default=-2, description="Layer number which has to be supervised.")
    alignment_heads: int = Field(
        default=0,
        description="Number of cross attention heads per layer to supervise with.",
    )
    full_context_alignment: bool = Field(
        default=False,
        description="Whether alignment is conditioned on full target context.",
    )
    lambda_align: float = Field(
        default=0.0,
        description="Lambda value for alignement loss of Garg et al, 2019 " "(https://arxiv.org/abs/1909.02074)",
    )
    LM_type: Literal["causal", "prefix"] = Field(
        default="causal",
        description="TransformerDecoder LM type (causal = classic, or prefix LM https://arxiv.org/pdf/2308.06912)",
    )
    merged_attention: bool = Field(
        default=False,
        description="Attend to decoder and encoder keys together using shared projections and a single softmax.",
    )
    cross_attention_hidden_size: int | None = Field(
        default=None,
        description="Encoder width for cross-attention keys and values. Defaults to the decoder hidden size.",
    )
    final_logit_softcap: float | None = Field(
        default=None,
        gt=0,
        description="Cap vocabulary logits with a scaled tanh before sampling or computing the loss.",
    )
    layer_types: List[str] | None = Field(
        default=None,
        description="Per-layer types for hybrid architectures (e.g. Qwen3.5, Gemma4). "
        "Supported values: 'full_attention', 'sliding_attention', 'linear_attention'. "
        "When None, all layers use full attention.",
    )
    global_head_dim: int | None = Field(
        default=None,
        description="Head dimension for 'full_attention' layers when different from head_dim. "
        "Used by Gemma4 where full_attention layers use a larger head_dim than sliding_attention layers.",
    )
    global_heads_kv: int | None = Field(
        default=None,
        description="Number of KV heads for 'full_attention' layers when different from heads_kv. "
        "Used by Gemma4. When None, falls back to heads_kv.",
    )
    linear_output_gate: Literal["silu", "sigmoid"] = Field(
        "silu", description="Gate function used in the linear-attention output norm."
    )
    linear_recurrent_dtype: Literal["float32", "bfloat16"] | None = Field(
        None, description="Dtype of the linear-attention recurrent state."
    )
    linear_conv_kernel_dim: int = Field(
        default=4,
        description="Convolution kernel size for linear attention layers (Qwen3.5 GatedDeltaNet).",
    )
    linear_key_head_dim: int = Field(
        default=128,
        description="Key head dimension for linear attention layers (Qwen3.5 GatedDeltaNet).",
    )
    linear_value_head_dim: int = Field(
        default=128,
        description="Value head dimension for linear attention layers (Qwen3.5 GatedDeltaNet).",
    )
    linear_num_key_heads: int = Field(
        default=16,
        description="Number of key heads for linear attention layers (Qwen3.5 GatedDeltaNet).",
    )
    linear_num_value_heads: int = Field(
        default=32,
        description="Number of value heads for linear attention layers (Qwen3.5 GatedDeltaNet).",
    )

    num_mtp_heads: int = Field(
        default=0,
        description="Number of Multi-Token Prediction auxiliary heads (0 = disabled). "
        "Each head predicts one extra future token during training. "
        "See https://arxiv.org/abs/2412.19437 (DeepSeek-V3).",
    )
    mtp_lambda: float = Field(
        default=0.1,
        description="Loss weight applied to the average of MTP auxiliary head losses. "
        "Only used when num_mtp_heads > 0.",
    )
    mtp_emb_norm: bool = Field(
        default=False,
        description="Apply an MTP-specific normalization to target embeddings "
        "before combining them with hidden states.",
    )

    @model_validator(mode="after")
    def _validate_transformer_decoder_config(self):
        # When head_dim is explicitly set (e.g. Qwen3.5 MoE: head_dim=256,
        # heads=24, hidden_size=5120), the projection size is heads*head_dim
        # which may differ from hidden_size, so skip the divisibility check.
        if self.head_dim is None and self.hidden_size % self.heads != 0:
            raise ValueError(
                "Transformer Model dimension {} must be divisible by the number of heads {}".format(
                    self.hidden_size, self.heads
                )
            )
        if self.ngram_embedding is not None:
            layers = self.ngram_embedding.layers
            if not layers:
                raise ValueError("ngram_embedding needs at least one layer index")
            if len(set(layers)) != len(layers):
                raise ValueError(f"ngram_embedding layer indices must be unique, got {layers}")
            if min(layers) < 0 or max(layers) >= self.layers:
                raise ValueError(f"ngram_embedding layer indices must be in [0, {self.layers}), got {layers}")
        if self.merged_attention:
            if self.cross_attention_hidden_size not in (None, self.hidden_size):
                raise ValueError("merged_attention requires cross_attention_hidden_size to match decoder hidden_size")
            if self.indexed_attention is not None:
                raise ValueError("merged_attention is incompatible with indexed_attention")
        if self.indexed_attention is not None:
            attention = self.indexed_attention
            if attention.token_budget < attention.group_size:
                raise ValueError(
                    f"indexed_attention token_budget ({attention.token_budget}) must cover at least "
                    f"one group of {attention.group_size} keys"
                )
        return self


class AudioEncoderConfig(TransformerConfig, EncoderConfig):
    """Configuration for audio encoder."""

    encoder_type: Literal["audio"] = Field(
        default="audio", description="Encoder layer type. Pins this config to the ``audio`` encoder."
    )
    num_mel_bins: int = Field(default=80, description="Number of mel spectrogram bins.")
    max_source_positions: int = Field(
        default=1500, description="Maximum number of source positions (time frames after conv stem)."
    )
    # Audio encoder uses learned positional embeddings in the encoder itself, not RoPE
    position_encoding_type: PositionEncodingType | None = Field(
        default=None, description="Position encoding of the audio encoder; ``None`` means self-attention adds none."
    )
    # Audio signal processing
    sample_rate: int = Field(default=16000, description="Audio sample rate in Hz.")
    chunk_length: int = Field(default=30, description="Audio chunk length in seconds.")
    n_fft: int = Field(default=400, description="FFT window size for mel spectrogram.")
    hop_length: int = Field(default=160, description="Hop length for mel spectrogram.")
    timestamp_resolution: float = Field(default=0.02, description="Time resolution per timestamp token in seconds.")

    @property
    def data_type(self) -> str:
        return "audio"


class Wav2Vec2TransformerConfig(TransformerConfig):
    """Pin the same architecture for both model-level overrides and encoder settings."""

    position_encoding_type: Literal[None] = Field(default=None, description="Positions use a grouped convolution.")
    encoder_layer_style: Literal["postnorm"] = Field(default="postnorm", description="Post-norm Transformer blocks.")
    layer_norm: Literal["standard"] = Field(default="standard", description="Use standard layer normalization.")
    mlp_activation_fn: Literal["gelu"] = Field(default="gelu", description="Feed-forward activation.")
    add_qkvbias: Literal[True] = Field(default=True, description="Use biased attention projections.")
    add_key_bias: Literal[True, None] = Field(default=None, description="Key bias follows the QKV bias setting.")
    add_final_linear_bias: Literal[True] = Field(default=True, description="Use a biased attention output.")
    add_ffnbias: Literal[True] = Field(default=True, description="Use biased feed-forward projections.")


class Wav2Vec2EncoderConfig(Wav2Vec2TransformerConfig, EncoderConfig):
    """Raw-waveform Wav2Vec2 with group-normalised features and post-norm blocks."""

    encoder_type: Literal["wav2vec2"] = Field(default="wav2vec2", description="Wav2Vec2 waveform encoder.")
    sample_rate: int = Field(default=16000, gt=0, description="Waveform sample rate in Hz.")
    normalize: bool = Field(default=True, description="Normalise each waveform to zero mean and unit variance.")
    conv_dim: list[int] = Field(default=[512] * 7, min_length=1, description="Feature channels per convolution.")
    conv_kernel: list[int] = Field(default=[10, 3, 3, 3, 3, 2, 2], description="Feature kernel widths.")
    conv_stride: list[int] = Field(default=[5, 2, 2, 2, 2, 2, 2], description="Feature strides.")
    pos_kernel: int = Field(default=128, gt=0, description="Positional convolution width.")
    pos_groups: int = Field(default=16, gt=0, description="Positional convolution groups.")

    @model_validator(mode="after")
    def validate_convolutions(self):
        if (
            not len(self.conv_dim) == len(self.conv_kernel) == len(self.conv_stride)
            or min(self.conv_dim + self.conv_kernel + self.conv_stride) < 1
        ):
            raise ValueError("Wav2Vec2 requires matching positive convolution dimensions, kernels and strides.")
        return self

    @property
    def data_type(self) -> str:
        return "audio"


class ConformerEncoderConfig(TransformerConfig, EncoderConfig):
    encoder_type: Literal["conformer"] = Field(default="conformer", description="FastConformer audio encoder.")
    num_mel_bins: int = Field(default=128, gt=0, description="Number of input mel bins.")
    subsampling_channels: int = Field(default=256, gt=0, description="Channels in the convolutional subsampler.")
    subsampling_factor: Literal[8] = Field(default=8, description="Time reduction from three stride-two convolutions.")
    conv_kernel_size: int = Field(default=9, gt=0, description="Odd kernel width of the depthwise convolution.")
    convolution_bias: bool = Field(default=True, description="Add biases in each Conformer convolution block.")
    feed_forward_residual_scale: float = Field(default=0.5, description="Residual weight of each feed-forward block.")

    @field_validator("conv_kernel_size")
    @classmethod
    def _odd_kernel_size(cls, size):
        if size % 2 == 0:
            raise ValueError("Conformer convolution requires an odd kernel size.")
        return size

    @property
    def data_type(self) -> str:
        return "audio"


class AudioChunkingConfig(Config):
    strategy: Literal["energy"] = Field(default="energy", description="Split recordings at low-energy boundaries.")
    search_window_seconds: float = Field(default=5.0, ge=0, description="Seconds to search before the chunk limit.")
    energy_window_samples: int = Field(default=1600, gt=0, description="Samples per RMS energy measurement.")


class AudioAlignmentConfig(Config):
    """Encoder taps, CTC classes and mel-frame word boundary refinement."""

    word_timestamp_layer: int = Field(ge=0, description="Zero-based encoder block for CTC emissions.")
    word_boundary_layer: int = Field(ge=0, description="Zero-based encoder block for boundary refinement.")
    vocab_size: int = Field(gt=1, description="Number of CTC classes including the blank.")
    word_start_token: str = Field(default="▁", min_length=1, max_length=1, description="Word marker and CTC blank.")
    hidden_size: int = Field(gt=0, description="Width of the word boundary network.")
    kernel_size: int = Field(gt=0, description="Odd width of the boundary convolutions.")
    word_boundary_dilations: list[int] = Field(min_length=1, description="Dilation of each boundary block.")
    word_boundary_window_frames: int = Field(ge=0, description="Search radius around each coarse CTC boundary.")
    word_boundary_penalty: float = Field(ge=0, description="Cost per frame away from a CTC boundary.")
    word_boundary_min_duration_frames: int = Field(gt=0, description="Minimum refined word length in mel frames.")

    @model_validator(mode="after")
    def validate_convolutions(self):
        if self.kernel_size % 2 == 0 or min(self.word_boundary_dilations) < 1:
            raise ValueError("Word boundary convolutions require an odd kernel and positive dilations.")
        return self


class AudioFeatureConfig(Config):
    chunking: AudioChunkingConfig = Field(default_factory=AudioChunkingConfig, description="Long recording splits.")
    sample_rate: int = Field(default=16000, gt=0, description="Audio sample rate in Hz.")
    chunk_length: float = Field(default=35, gt=0, description="Maximum chunk duration in seconds.")
    n_fft: int = Field(default=512, gt=0, description="FFT size for mel features.")
    win_length: int = Field(default=400, gt=0, description="Hann window length in samples.")
    hop_length: int = Field(default=160, gt=0, description="Samples between successive feature frames.")
    preemphasis: float = Field(default=0.97, description="Pre-emphasis filter coefficient.")
    dither: float = Field(default=1e-5, ge=0, description="Standard deviation of the waveform dither noise.")


class VisionEncoderConfig(TransformerConfig, EncoderConfig):
    """
    Based on mistral-community/pixtral-12b, might evolve later.
    """

    encoder_type: Literal["vision"] = Field(
        default="vision", description="Encoder layer type. Pins this config to the ``vision`` encoder."
    )

    @property
    def data_type(self) -> str:
        return "vision"

    # default to Pixtral 12B settings, might change later
    num_channels: int | None = Field(3, description="Number of channels of the input images (3 for RGB).")
    image_size: int | None = Field(
        1024, description="Nominal image side in pixels; sets the patch grid to ``image_size // patch_size``."
    )
    patch_size: int | None = Field(
        16, description="Side length in pixels of one patch, used as convolution kernel and stride."
    )
    image_token_id: int | None = Field(
        10, description="Token id that marks image placeholders in the prompt."
    )  # pixtral uses 10, gemma3 uses 262144
    image_token_id_list: List[int] | None = Field(default=None, description="includes other image_token ids")
    mm_tokens_per_image: int | None = Field(
        256, description="Visual tokens produced per image; its square root sets the pooling grid side."
    )  # added for gemma3
    layernorm_pre: bool = Field(
        True, description="Apply the pre-encoder LayerNorm to the patch embeddings."
    )  # True for pixtral/mistral/deepseek False for gemma3/hunyuan
    layernorm_post: bool = Field(
        False, description="Apply a final LayerNorm to the encoder output."
    )  # False for pixtral/mistral/deepseek/hunyuan True for gemma3
    patch_conv_bias: bool = Field(
        False, description="Add a bias to the patch-embedding convolution."
    )  # False for pixtral/mistral True for gemma3

    encoder_sam: bool = Field(
        False, description="Run the DeepSeek SAM image encoder as an extra first vision stage."
    )  # True for DeepSeekOCR (Segment Anything Model as 1st step)
    use_class_embedding: bool = Field(False, description="Prepend a learned class embedding to the patch sequence.")
    axial_class_token: bool = Field(
        False, description="Use a leading class token with axial 2D RoPE and bilinear absolute positions."
    )
    layer_scale: bool = Field(False, description="Add learnable per-channel scales to the attention and MLP residuals.")
    projector_hidden_size: int | None = Field(
        None, description="Hidden width of the two-layer MLP in the spatial-merge projector."
    )
    pooling_kernel_size: int = Field(
        1, description="Average-pool kernel that downsamples patches in the vision adapter (1 keeps all)."
    )  # avg-pool kernel for vision adapter (1=no pool, 3=Gemma4)

    # Qwen3.5 VL / Qwen3 VL style options
    temporal_patch_size: int = Field(
        default=1,
        description="Temporal kernel size for Conv3D patch embedding. "
        "When >1 a nn.Conv3d is used (e.g. Qwen3.5 VL uses 2).",
    )
    num_position_embeddings: int | None = Field(
        default=None,
        description="Size of the absolute position embedding table "
        "(Qwen3.5 VL uses 2304 = 48×48). When set together with "
        "position_encoding_type=Rotary both absolute embeddings and "
        "2D RoPE are applied.",
    )
    position_embedding_size: int | None = Field(
        default=None,
        description="Size of the learnable 2D position embedding table per axis "
        "(Gemma4 uses 10240). When set, a parameter of shape "
        "[2, position_embedding_size, hidden_size] is created and added to "
        "patch embeddings using (x, y) patch coordinates.",
    )
    standardize: bool = Field(
        default=False,
        description="When True, apply learned std_bias/std_scale normalization "
        "to the encoder output (Gemma4 31B dense model).",
    )


# use Field with default= + description would be more readable
# was inheriting from VocabConfig, but removed for now to facilitate inference tests
# could we have different BaseModelConfig classes (inheriting from a base one)
# for different architectures / model types?
class BaseModelConfig(Config):
    # some experiments around nested config
    embeddings: EmbeddingsConfig = Field(
        default_factory=EmbeddingsConfig,
        description="Contains most of the args useful to build the Embeddings module.",
    )
    encoder: (
        Union[
            TransformerEncoderConfig,
            RnnEncoderConfig,
            CnnEncoderConfig,
            MeanEncoderConfig,
            VisionEncoderConfig,
            AudioEncoderConfig,
            Wav2Vec2EncoderConfig,
            ConformerEncoderConfig,
        ]
        | None
    ) = Field(
        default=None,
        discriminator="encoder_type",
        description="Major parameters of an encoder.",
    )  # we shall use discriminators here
    decoder: (
        Union[
            TransformerDecoderConfig,
            RnnDecoderConfig,
            CnnDecoderConfig,
        ]
        | None
    ) = Field(
        default=None,
        discriminator="decoder_type",
        description="Major parameters of a decoder.",
    )  # we shall use discriminators here

    # model level stuff that may override enc/dec level
    hidden_size: int = Field(
        default=-1,
        description="Size of hidden states. Overwrites [encoder/decoder].hidden_size if set.",
    )
    word_vec_size: int = Field(default=-1, description="Word embedding size for src and tgt.")
    layers: int = Field(
        default=-1,
        description="Number of layers in both encoder and decoder " "(will overwrite enc_layers/dec_layers).",
    )
    transformer_ff: int = Field(default=-1, description="Size of hidden transformer feed-forward.")
    moe_transformer_ff: int | None = Field(default=None, description="Size of hidden moe transformer feed-forward.")

    share_decoder_embeddings: bool = Field(
        default=False,
        description="Use a share weight matrix for the input and output " "word embeddings in the decoder.",
    )
    share_embeddings: bool = Field(
        default=False,
        description="Share the word embeddings between encoder and decoder. "
        "Need to use shared vocabulary for this option.",
    )
    input_feed: int = Field(
        default=1,
        description="Feed the context vector at each time step as additional input "
        "(via concatenation with the word embeddings) to the decoder.",
    )  # is this useful / working anymore?
    generator_function: Literal["softmax", "sparsemax"] = Field(
        default="softmax",
        description="Which function to use for generating probabilities " "over the target vocabulary.",
    )
    generator_bias: bool = Field(
        default=True,
        description="Control whether or not the generator Linear module has bias weights.",
    )
    adapter_bias: bool = Field(
        default=False,
        description="Control whether or not the adapter module has bias weights.",
    )
    projector_activation_fn: ActivationFunction | None = Field(
        default=ActivationFunction.relu,
        description="The activation function to use in adapter projector layer.",
    )
    spatial_merge_size: int | None = Field(
        default=1,
        description="Control the presence and size of patch merger (Mistral3)",
    )

    add_estimator: bool = Field(default=False, description="Add estimator layer")
    estimator_type: Literal["average", "last_token", "first_token"] = Field(
        default="average",
        description="Which hidden_states to use to feed the estimator",
    )
    estimator_layer_mix: Literal["softmax", "sparsemax"] | None = Field(
        default=None, description="Learned layer mixing for a first-token encoder estimator"
    )
    estimator_layer_mix_norm: bool = Field(default=False, description="Normalize each layer before mixing")
    estimator_hidden_sizes: List[int] | None = Field(
        default=None,
        description="Hidden layer sizes of the estimator MLP. Defaults to FeedForward's [3072, 1024]. "
        "Set explicitly to warm-start a COMET-style estimator head with its original dimensions.",
    )
    estimator_activations: str | None = Field(
        default=None,
        description="Activation of the estimator hidden layers (e.g. 'Tanh' for COMET heads). "
        "Defaults to FeedForward's ReLU.",
    )

    left_pad: bool = Field(default=False, description="Enable left-padding, useful for some LLMs.")
    huggingface_model: str | None = Field(default=None, description="Original huggingface model.")
    eole_version: str | None = Field(
        default=eole.__version__,
        description="Eole version used to convert/train/save the model.",
    )

    @field_validator("spatial_merge_size")
    @classmethod
    def validate_merge_size(cls, v: int | None) -> int:
        return 1 if v is None else v

    @property
    def model_type(self) -> ModelType:
        if self.decoder is None:
            return ModelType.ENCODER
        elif self.encoder is None:
            return ModelType.DECODER
        else:
            return ModelType.ENCODER_DECODER

    @field_validator("encoder", "decoder", "embeddings", mode="before")
    @classmethod
    def str_to_dict(cls, v) -> Dict:
        if isinstance(v, str):
            # not sure about this patch to allow forcing encoder/decoder to None
            if v == "None":
                return None
            try:
                w = ast.literal_eval(v)
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f"Invalid literal value: {v!r}") from exc
            return w
        return v

    architecture: str | None = Field(
        default=None,
        description="Model architecture, e.g. ``transformer`` or ``transformer_lm``. Selects the model config class.",
    )

    # Each architecture sets the two attributes below and inherits the validators
    # that consume them, so the encoder/decoder types are forced in one place.
    # None leaves the corresponding section untouched.
    _architecture_name: ClassVar[str] = "custom"
    _encoder_decoder_types: ClassVar[tuple[str | None, str | None]] = (None, None)

    @model_validator(mode="before")
    @classmethod
    def default_architecture(cls, data: Any) -> Any:
        """Tag the config with its architecture when the input does not say."""
        if isinstance(data, dict) and "architecture" not in data:
            data["architecture"] = cls._architecture_name
        return data

    @model_validator(mode="before")
    @classmethod
    def encoder_decoder_type(cls, data: Any) -> Any:
        """Force the encoder and decoder types of this architecture.

        A section passed inline (``{"encoder": {...}}``) is completed rather than
        replaced, so the input may still tune it.
        """
        if not isinstance(data, dict):
            return data
        for section, section_type in zip(("encoder", "decoder"), cls._encoder_decoder_types):
            if section_type is None:
                continue
            # Assignment validation passes already constructed sections back through this validator.
            if isinstance(data.get(section), Config):
                continue
            if section in data:
                data[section][section + "_type"] = section_type
            else:
                data[section] = {section + "_type": section_type}
        return data

    def update_model_opts(self):
        update_dict = {}
        if self.embeddings is not None and self.embeddings.word_vec_size > 0:
            update_dict["embeddings"] = {
                "src_word_vec_size": self.embeddings.word_vec_size,
                "tgt_word_vec_size": self.embeddings.word_vec_size,
            }
        if self.embeddings is not None and "embeddings" in update_dict.keys():
            self.embeddings.update(**update_dict.pop("embeddings"))

        if getattr(self.encoder, "encoder_type", None) == "brnn" and self.decoder.decoder_type == "rnn":
            if "decoder" not in update_dict:
                update_dict["decoder"] = {}
            update_dict["decoder"]["bidirectional_encoder"] = True

        if self.encoder is not None and hasattr(self.encoder, "src_word_vec_size"):
            update_dict["encoder"] = {"src_word_vec_size": self.embeddings.src_word_vec_size}
            if getattr(self.encoder, "encoder_type", None) == "transformer":
                update_dict["encoder"].update(
                    {
                        "position_encoding_type": self.embeddings.position_encoding_type,
                        "n_positions": self.embeddings.n_positions,
                    }
                )
                update_dict["position_encoding_type"] = self.embeddings.position_encoding_type
        if self.encoder is not None and "encoder" in update_dict.keys():
            self.encoder.update(**update_dict.pop("encoder"))

        if self.decoder is not None:
            if "decoder" not in update_dict:
                update_dict["decoder"] = {}
            update_dict["decoder"]["tgt_word_vec_size"] = self.embeddings.tgt_word_vec_size
            if getattr(self.decoder, "decoder_type", None) == "transformer":
                update_dict["decoder"].update(
                    {
                        "position_encoding_type": self.embeddings.position_encoding_type,
                        "n_positions": self.embeddings.n_positions,
                    }
                )
                update_dict["position_encoding_type"] = self.embeddings.position_encoding_type

        if self.decoder is not None and "decoder" in update_dict.keys():
            self.decoder.update(**update_dict.pop("decoder"))

        self.update(**update_dict)

        # causing some weird recursion issue in unit test, to investigate
        # if self.encoder is not None:
        #     self.brnn = self.encoder.encoder_type == "brnn"

    @model_validator(mode="after")
    def _override_values(self):
        # aggregate all fields in a single dict,
        # and update once to prevent validation mismatch
        embeddings_fields = {}
        encoder_fields = {}
        decoder_fields = {}
        for field in self.model_fields_set:
            if hasattr(self.embeddings, field) and field not in self.embeddings.model_fields_set:
                embeddings_fields[field] = getattr(self, field)
            if hasattr(self.encoder, field) and field not in self.encoder.model_fields_set:
                encoder_fields[field] = getattr(self, field)
            if hasattr(self.decoder, field) and field not in self.decoder.model_fields_set:
                decoder_fields[field] = getattr(self, field)
        if self.embeddings is not None:
            self.embeddings.update(**embeddings_fields)
        if self.encoder is not None:
            self.encoder.update(**encoder_fields)
        if self.decoder is not None:
            self.decoder.update(**decoder_fields)
        return self

    @model_validator(mode="after")
    def _validate_model_config(self):
        self.update_model_opts()

        # Audio and vision encoders may project their states to the decoder width.
        if (
            self.encoder is not None
            and self.decoder is not None
            and self.encoder.data_type == "text"
            and self.encoder.hidden_size != self.decoder.hidden_size
            and getattr(self.decoder, "cross_attention_hidden_size", None) != self.encoder.hidden_size
        ):
            raise ValueError("The encoder and decoder must have the same hidden size for seq2seq models.")

        if self.share_embeddings:
            if self.encoder is None or self.decoder is None:
                raise ValueError("--share_embeddings is for EncoderDecoder models only.")

        return self


class CustomModelConfig(TransformerConfig, BaseModelConfig):
    """
    Wrap anything that does not fit a set common architecture.
    """

    architecture: Literal["custom"] = Field(
        default="custom", description="Model architecture. Pins this config to the ``custom`` model."
    )


class RnnModelConfig(RnnConfig, BaseModelConfig):
    architecture: Literal["rnn"] = Field(
        default="rnn", description="Model architecture. Pins this config to the ``rnn`` model."
    )

    _architecture_name: ClassVar[str] = "rnn"
    _encoder_decoder_types: ClassVar[tuple[str | None, str | None]] = ("rnn", "rnn")


class CnnModelConfig(CnnConfig, BaseModelConfig):
    architecture: Literal["cnn"] = Field(
        default="cnn", description="Model architecture. Pins this config to the ``cnn`` model."
    )

    _architecture_name: ClassVar[str] = "cnn"
    _encoder_decoder_types: ClassVar[tuple[str | None, str | None]] = ("cnn", "cnn")


class TransformerModelConfig(TransformerConfig, BaseModelConfig):
    """
    Facilitate setting some transformer specific params at model level.
    """

    architecture: Literal["transformer"] = Field(
        default="transformer", description="Model architecture. Pins this config to the ``transformer`` model."
    )

    _architecture_name: ClassVar[str] = "transformer"
    _encoder_decoder_types: ClassVar[tuple[str | None, str | None]] = ("transformer", "transformer")


class TransformerLMModelConfig(TransformerConfig, BaseModelConfig):
    """
    Facilitate setting some transformer specific params at model level.
    """

    architecture: Literal["transformer_lm"] = Field(
        default="transformer_lm", description="Model architecture. Pins this config to the ``transformer_lm`` model."
    )

    # force encoder to None in TransformerLM case
    encoder: None = Field(default=None, description="Major parameters of an encoder.")

    _architecture_name: ClassVar[str] = "transformer_lm"
    _encoder_decoder_types: ClassVar[tuple[str | None, str | None]] = (None, "transformer")


class VisionTransformerLMModelConfig(TransformerConfig, BaseModelConfig):
    architecture: Literal["vision_transformer_lm"] = Field(
        default="vision_transformer_lm",
        description="Model architecture. Pins this config to the ``vision_transformer_lm`` model.",
    )

    adapter: str | None = Field(default="llava", description="Adapter type to use in the model.")

    _architecture_name: ClassVar[str] = "vision_transformer_lm"
    _encoder_decoder_types: ClassVar[tuple[str | None, str | None]] = ("vision", "transformer")

    @property
    def image_size(self):
        return self.encoder.image_size

    @property
    def patch_size(self):
        return self.encoder.patch_size


class Wav2Vec2ModelConfig(Wav2Vec2TransformerConfig, BaseModelConfig):
    architecture: Literal["wav2vec2"] = Field(default="wav2vec2", description="Encoder-only Wav2Vec2 speech model.")
    decoder: None = Field(default=None, description="Wav2Vec2 has no autoregressive decoder.")
    ctc_vocab_size: int | None = Field(default=None, gt=1, description="Number of CTC labels including blank.")
    word_delimiter_token: str = Field(default="|", min_length=1, description="CTC word separator.")

    _architecture_name: ClassVar[str] = "wav2vec2"
    _encoder_decoder_types: ClassVar[tuple[str | None, str | None]] = ("wav2vec2", None)

    @model_validator(mode="after")
    def _validate_dimensions(self):
        # Check the effective dimensions after model-level overrides have been applied.
        encoder = self.encoder
        if min(encoder.hidden_size, encoder.heads, encoder.layers, encoder.transformer_ff) < 1:
            raise ValueError("Wav2Vec2 encoder dimensions must be positive.")
        if encoder.hidden_size % encoder.pos_groups or encoder.hidden_size % encoder.heads:
            raise ValueError("Wav2Vec2 hidden size must be divisible by positional groups and attention heads.")
        if encoder.heads_kv not in (None, encoder.heads) or encoder.dim_per_head * encoder.heads != encoder.hidden_size:
            raise ValueError("Wav2Vec2 requires full-width multi-head attention.")
        return self


class CohereASRV2ModelConfig(TransformerConfig, BaseModelConfig):
    """Cohere Transcribe 2 and Nano: FastConformer with a prompted text decoder."""

    architecture: Literal["cohere_asr_v2"] = Field(default="cohere_asr_v2", description="Cohere Transcribe 2 model.")
    audio_features: AudioFeatureConfig = Field(description="Log-mel feature extraction and chunking settings.")
    alignment_head: AudioAlignmentConfig | None = Field(default=None, description="Native word timestamp heads.")
    decoder_prompt: list[str] = Field(min_length=1, description="Prompt tokens including the decoder start token.")
    languages: list[str] = Field(description="Language codes accepted by the transcription prompt.")
    auto_language_token: str = Field(description="Language slot value for automatic language recognition.")

    _architecture_name: ClassVar[str] = "cohere_asr_v2"
    _encoder_decoder_types: ClassVar[tuple[str | None, str | None]] = ("conformer", "transformer")

    @model_validator(mode="after")
    def validate_alignment_layers(self):
        head = self.alignment_head
        if head is not None and max(head.word_timestamp_layer, head.word_boundary_layer) >= self.encoder.layers:
            raise ValueError("Word alignment layers must be within the encoder stack.")
        return self


class WhisperModelConfig(TransformerConfig, BaseModelConfig):
    """Configuration for Whisper speech-to-text models."""

    architecture: Literal["whisper"] = Field(
        default="whisper", description="Model architecture. Pins this config to the ``whisper`` model."
    )
    suppress_tokens: List[int] | None = Field(
        default=None,
        description="List of token IDs to suppress during audio decoding.",
    )
    begin_suppress_tokens: List[int] | None = Field(
        default=None,
        description="List of token IDs to suppress at the first generated position.",
    )
    no_timestamps_token_id: int | None = Field(
        default=None,
        description="Token ID for the no-timestamps token in audio models.",
    )
    word_timestamp_heads: List[List[int]] | None = Field(
        default=None,
        description="List of [layer, head] pairs for word-level timestamp extraction "
        "(mapped from alignment_heads in HF generation_config).",
    )
    median_filter_width: int = Field(
        default=7,
        description="Median filter width for word-level timestamp smoothing.",
    )

    _architecture_name: ClassVar[str] = "whisper"
    _encoder_decoder_types: ClassVar[tuple[str | None, str | None]] = ("audio", "transformer")

    @model_validator(mode="after")
    def _bound_decoder_positions(self):
        # Older Whisper conversions store the target limit on the learned
        # embeddings, leaving the generic 8192-position decoder default.
        # Apply the bound when loading as well as converting checkpoints.
        if self.embeddings.position_encoding_type == PositionEncodingType.Learned:
            positions = self.embeddings.n_positions
            if positions is not None and 0 < positions < self.decoder.max_position_embeddings:
                self.decoder.max_position_embeddings = positions
        return self


class TransformerEncoderModelConfig(TransformerConfig, BaseModelConfig):
    """
    Facilitate setting some transformer specific params at model level.
    """

    architecture: Literal["transformer_encoder"] = Field(
        default="transformer_encoder",
        description="Model architecture. Pins this config to the ``transformer_encoder`` model.",
    )

    # force decoder to None in TransformerEncoder case
    decoder: None = Field(default=None, description="Major parameters of a decoder.")

    _architecture_name: ClassVar[str] = "transformer_encoder"
    _encoder_decoder_types: ClassVar[tuple[str | None, str | None]] = ("transformer", None)


class TransformerEncoderScorerModelConfig(BaseModelConfig):
    architecture: Literal["transformer_encoder_scorer"] = Field(
        default="transformer_encoder_scorer",
        description="Model architecture. Pins this config to the ``transformer_encoder_scorer`` model.",
    )
    encoder: TransformerEncoderConfig | None = Field(
        default_factory=TransformerEncoderConfig,
        description="Transformer encoder settings for encoder scorer models.",
    )
    decoder: None = Field(default=None, description="Encoder scorer models do not use a decoder.")

    scoring_type: Literal["comet", "pooled_regression"] = Field(
        default="comet", description="Scoring path: the COMET head (``comet``) or a pooled regression."
    )
    pretrained_model: str = Field(
        default="xlm-roberta-large",
        description="HuggingFace encoder repo id recorded when converting a COMET checkpoint.",
    )
    class_identifier: Literal[
        "regression_metric", "referenceless_regression_metric", "unified_metric", "xcomet_metric"
    ] = Field(
        default="regression_metric",
        description="Metric family whose score head is built: regression, unified or XCOMET.",
    )
    requires_reference: bool = Field(
        default=True, description="Build reference-side features and require reference ids at prediction."
    )
    pool: Literal["avg", "max", "cls"] = Field(
        default="avg", description="Sentence pooling over tokens: ``avg``, ``max`` or ``cls``."
    )
    layer: str = Field(
        default="mix", description="Encoder layer feeding the scorer, or ``mix`` for a learned mix of all layers."
    )
    layer_transformation: Literal["softmax", "sparsemax"] = Field(
        default="softmax", description="Normalization of the learned layer-mix weights: ``softmax`` or ``sparsemax``."
    )
    layer_norm: bool = Field(default=False, description="Normalize each layer representation before weighting it.")
    input_segments: List[str] = Field(
        default_factory=lambda: ["mt", "src", "ref"],
        description="Segments concatenated into the scorer input, in order (mt, src, ref).",
    )
    word_layer: int | None = Field(default=None, description="Hidden-state layer used for the XCOMET error-tag logits.")
    error_labels: List[str] = Field(
        default_factory=lambda: ["minor", "major", "critical"],
        description="Severity labels decoded into error tags, from minor to critical.",
    )
    input_weights_spans: List[float] = Field(
        default_factory=lambda: [0.1667, 0.3333, 0.5],
        description="Per-segment weights averaging the three error-probability views.",
    )
    score_weights: List[float] = Field(
        default_factory=lambda: [0.12, 0.33, 0.33, 0.22],
        description="Weights of the three regression views and of the MQM term.",
    )
    decoding_threshold: float | None = Field(
        default=None, description="Error probability above which a tag wins over the outside label."
    )
    hidden_sizes: List[int] = Field(
        default_factory=lambda: [3072, 1024], description="Hidden widths of the score regression head."
    )
    activations: str = Field(default="Tanh", description="Activation applied in the estimator hidden layers.")
    final_activation: str | None = Field(
        default=None, description="Optional activation applied after the estimator output layer."
    )
    dropout: float = Field(default=0.1, description="Dropout rate of the estimator head and of the encoder embeddings.")
    norm_eps: float = Field(default=1e-5, description="LayerNorm epsilon of the encoder embedding layer norm.")
    encoder_architecture: Literal["XLMRobertaForMaskedLM", "XLMRobertaXLForMaskedLM"] = Field(
        default="XLMRobertaForMaskedLM",
        description="Encoder checkpoint layout: ``XLMRobertaForMaskedLM`` or its XL variant.",
    )

    _architecture_name: ClassVar[str] = "transformer_encoder_scorer"
    _encoder_decoder_types: ClassVar[tuple[str | None, str | None]] = ("transformer", None)

    @model_validator(mode="after")
    def sync_family_fields(self):
        if self.scoring_type == "comet":
            expected_requires_reference = self.class_identifier == "regression_metric" or (
                self.class_identifier == "unified_metric" and "ref" in self.input_segments
            )
            if self.requires_reference != expected_requires_reference:
                object.__setattr__(self, "requires_reference", expected_requires_reference)
            if self.class_identifier == "xcomet_metric":
                if self.error_labels != ["minor", "major", "critical"]:
                    raise ValueError("xcomet_metric expects error_labels=['minor', 'major', 'critical'].")
                if len(self.input_weights_spans) != 3:
                    raise ValueError("xcomet_metric expects exactly 3 input_weights_spans values.")
                if len(self.score_weights) != 4:
                    raise ValueError("xcomet_metric expects exactly 4 score_weights values.")
        elif self.scoring_type == "pooled_regression":
            if len(self.input_segments) != 1:
                raise ValueError("pooled_regression expects exactly one input segment.")
            if self.class_identifier == "unified_metric":
                raise ValueError("pooled_regression does not support class_identifier='unified_metric'.")
            if self.requires_reference:
                raise ValueError("pooled_regression should set requires_reference=false.")
        return self


class TransformerEncoderDecoderScorerModelConfig(TransformerModelConfig):
    architecture: Literal["transformer_encoder_decoder_scorer"] = Field(
        default="transformer_encoder_decoder_scorer",
        description="Model architecture. Pins this config to the ``transformer_encoder_decoder_scorer`` model.",
    )
    scoring_type: str = Field(
        default="token_regression", description="Scorer family; the MetricX scorer requires ``metricx``."
    )
    input_mode: str = Field(
        default="reference", description="Declared scoring mode of the checkpoint, used when no mode is given."
    )
    default_input_mode: str = Field(
        default="reference", description="Fallback input mode, which must appear in ``supported_input_modes``."
    )
    supported_input_modes: List[str] = Field(
        default_factory=lambda: ["reference"], description="Input modes this checkpoint accepts; any other is rejected."
    )
    input_templates: Dict[str, str] = Field(
        default_factory=lambda: {"reference": "{src} {tgt} {ref}"},
        description="Per-mode prompt template, filled with src/tgt/ref before scoring.",
    )
    requires_reference: bool = Field(
        default=True, description="Kept for compatibility; ``input_templates`` decides whether a reference is needed."
    )
    strip_eos: bool = Field(default=True, description="Drop a trailing EOS token from the encoded scorer input.")
    score_token_id: int = Field(default=250089, description="Vocabulary id whose logit is read as the raw score.")
    score_position: int = Field(default=0, description="Decoder position whose logit supplies the score.")
    decoder_input_length: int = Field(default=2, description="Number of start tokens fed to the decoder when scoring.")
    score_min: float = Field(default=0.0, description="Lower clamp bound applied to the returned scores.")
    score_max: float = Field(default=25.0, description="Upper clamp bound applied to the returned scores.")
    max_length: int = Field(
        default=1536, description="Maximum token count of a scorer input; longer inputs are truncated."
    )
    output_scale: bool = Field(
        default=True, description="Scale decoder states by ``hidden_size ** -0.5`` before the output layer."
    )

    _architecture_name: ClassVar[str] = "transformer_encoder_decoder_scorer"

    @model_validator(mode="after")
    def validate_decoder_scoring(self):
        if not self.supported_input_modes:
            raise ValueError("supported_input_modes must not be empty.")
        if self.default_input_mode not in self.supported_input_modes:
            raise ValueError("default_input_mode must be included in supported_input_modes.")
        if self.input_mode not in self.supported_input_modes:
            raise ValueError("input_mode must be included in supported_input_modes.")
        missing_templates = [mode for mode in self.supported_input_modes if mode not in self.input_templates]
        if missing_templates:
            raise ValueError("input_templates must define every supported_input_mode.")
        if self.decoder_input_length < 1:
            raise ValueError("decoder_input_length must be >= 1.")
        if self.score_position < 0:
            raise ValueError("score_position must be >= 0.")
        if self.score_position >= self.decoder_input_length:
            raise ValueError("score_position must be < decoder_input_length.")
        return self


# Facilitate transparent instanciation from dumped fields
# https://stackoverflow.com/a/76538571
ModelConfig = Annotated[
    Union[
        TransformerModelConfig,
        TransformerLMModelConfig,
        VisionTransformerLMModelConfig,
        WhisperModelConfig,
        Wav2Vec2ModelConfig,
        CohereASRV2ModelConfig,
        TransformerEncoderModelConfig,
        TransformerEncoderScorerModelConfig,
        TransformerEncoderDecoderScorerModelConfig,
        RnnModelConfig,
        CnnModelConfig,
        CustomModelConfig,
    ],
    Field(discriminator="architecture"),  # noqa: F821
]

build_model_config = TypeAdapter(ModelConfig).validate_python
