from typing import List, Literal, Dict, Any  # noqa F401
from pydantic import PositiveInt, Field, field_validator, model_validator, computed_field
from functools import cached_property
import torch

from eole.config.config import Config, get_config_dict
from eole.config.common import RunningConfig, LoRaConfig, QuantizeConfig
from eole.utils.logging import logger

DPO_METRICS = {"dpo_loss": False, "preference_accuracy": True, "reward_margin": True}  # higher is better


class OptimizerConfig(Config):
    """
    Everything related to optimizers.
    Might be split into multiple subclasses later.
    Note: not fully sufficient (yet) to replace full opt namespace in build_torch_optimizer.
    Some other parameters (hidden_size, compute_dtype, etc.) are accessed.
    """

    optim: Literal[
        "sgd",
        "adagrad",
        "adadelta",
        "adam",
        "adamw",
        "muon",
        "sparseadam",
        "adafactor",
        "adamw8bit",
        "pagedadamw8bit",
        "pagedadamw32bit",
    ] = Field(
        default="sgd", description="Optimization method."
    )  # find a better way to list accepted values...
    adagrad_accumulator_init: float = Field(
        default=0,
        description="Initialize the accumulator values in adagrad. "
        "Mirrors initial_accumulator_value flag from tensorflow "
        "adagrad implementation (default 0.1 there).",
    )
    adam_beta1: float = Field(
        default=0.9,
        description="Beta1 parameter used by Adam. "
        "Almost without exception a value of 0.9 is used in the literature, "
        "seemingly giving good results, so we would discourage changing "
        "this value from the default without due consideration.",
    )
    adam_beta2: float = Field(
        default=0.999,
        description="Beta2 parameter used by Adam. "
        "Typically a value of 0.999 is recommended, "
        "as this is the value suggested by the original paper describing Adam, "
        "and is also the value adopted in other frameworks such as Tensorflow "
        "(https://www.tensorflow.org/api_docs/python/tf/train/AdamOptimizer) "
        "and Keras (https://keras.io/optimizers/). "
        "Whereas recently the paper Attention is All You Need suggested "
        "a value of 0.98 for beta2, this parameter may not work well "
        "for normal models / default baselines.",
    )
    adafactor_beta2: float = Field(
        default=-0.8, description="Beta2_decay parameter used by Adafactor - see Pytorch documentation. "
    )
    adam_eps: float = Field(default=1e-8, description="Adam epsilon to forward to torch Optimizer.")
    adafactor_eps: tuple[float | None, float] = Field(
        default=(None, 0.001), description="Adafactor epsilon to forward to torch Optimizer."
    )
    adafactor_d: float = Field(
        default=1.0, description="clipping threshold, used to avoid larger-than-desired updates."
    )
    weight_decay: float = Field(default=0.0, description="Weight decay to forward to torch Optimizer.")
    use_amp: bool = Field(default=True, description="Use torch mixed precision when compute_dtype is 16-bit.")
    learning_rate: float = Field(
        default=1.0,
        description="Starting learning rate. " "Recommended settings: " "sgd=1, adagrad=0.1, adadelta=1, adam=0.001.",
    )
    learning_rate_decay: float = Field(
        default=0.5,
        description="Decay learning rate by this much if steps have gone past start_decay_steps.",
    )
    start_decay_steps: int = Field(
        default=50000,
        description="Start decaying every decay_steps after this many steps.",
    )
    decay_steps: int = Field(default=10000, description="Frequency for learning rate decay, in steps.")
    decay_method: Literal["noam", "noamwd", "cosine", "rsqrt", "none"] = Field(
        default="none", description="Custom decay method to use."
    )
    warmup_steps: int = Field(default=4000, description="Number of warmup steps for custom decay.")
    resume_mode: Literal["auto", "restart", "exact"] = Field(
        default="auto",
        description="Restore indexed text automatically, restart data iteration or require exact recovery.",
    )
    reset_optim: Literal["none", "all", "states", "keep_states"] = Field(
        default="none",
        description=(
            "When loading train_from, none restores everything, all starts fresh, "
            "states resets optimizer state and AMP scaler but keeps the checkpoint training config "
            "(including learning rate) and step counters. keep_states restarts the schedule with the "
            "new config and restores moments and AMP scaler for the same optimizer."
        ),
    )  # note: this is validated against update_vocab in TrainingConfig


class TrainingConfig(
    RunningConfig,
    OptimizerConfig,
    LoRaConfig,
    QuantizeConfig,
):

    model_config = get_config_dict()
    model_config["arbitrary_types_allowed"] = True  # to allow torch.dtype

    # Init stuff
    param_init: float = Field(
        default=0.1,
        description="Support value for uniform distribution parameters initialization. "
        "Set to 0 not to use initialization.",
    )
    param_init_method: Literal["xavier_uniform", "uniform", "normal"] = Field(
        default="uniform", description="Parameter initialization method."
    )
    freeze_encoder: bool = Field(default=False, description="Freeze parameters in encoder.")
    freeze_decoder: bool = Field(default=False, description="Freeze parameters in decoder.")
    # Pretrained word vectors (might be deprecated)
    pre_word_vecs_enc: str | None = Field(
        default=None,
        description="If a valid path is specified, will load pretrained " "word embeddings on the encoder side.",
    )
    pre_word_vecs_dec: str | None = Field(
        default=None,
        description="If a valid path is specified, will load pretrained " "word embeddings on the decoder side.",
    )
    data_type: str | None = Field(
        default="text",
        description="Kind of data the model is trained on: ``text`` or ``audio``.",
    )
    bucket_size: int = Field(
        default=262144,
        description="A bucket is a buffer of bucket_size examples "
        "to pick from the various corpora. "
        "The dynamic iterator batches batch_size items "
        "from the bucket and shuffle them.",
    )
    bucket_size_init: int = Field(
        default=-1,
        description="Bucket size is initialized with this amount of examples " "(see bucket_size_increment).",
    )
    bucket_size_increment: int = Field(
        default=0,
        description="Bucket size incremented with this amount of examples " "at each new bucket (up to bucket_size).",
    )
    prefetch_factor: int = Field(
        default=200,
        description="Number of mini-batches loaded in advance to avoid "
        "the GPU waiting during processing of next bucket.",
    )
    save_format: Literal["pytorch", "safetensors"] = Field(
        default="pytorch", description="Format to save the model weights."
    )
    save_checkpoint_steps: int = Field(default=5000, description="Frequency of checkpoint saving (in steps).")
    keep_checkpoint: int = Field(default=-1, description="Number of checkpoints to retain. (-1 retains all)")
    train_from: str | None = Field(
        default=None,
        description="Pretrained model/checkpoint weights to continue training from.",
    )
    comet_data: str | None = Field(
        default=None,
        description="Prepared COMET-26 directory for native frozen-encoder joint score-head training.",
    )
    indexed_dataset: bool = Field(
        default=True, description="Save per-worker bucket positions for supported local text datasets."
    )
    num_workers: int = Field(
        default=2, description="Number of workers for pytorch.DataLoader objects."
    )  # dataloading related stuff (move to dataloader config ?
    batch_size: int = Field(default=64, description="Maximum batch size for training.")
    batch_size_multiple: int = Field(default=1, description="Batch size multiple for token batches.")
    batch_type: Literal["sents", "tokens"] = Field(default="sents", description="Batch grouping for batch_size.")
    normalization: Literal["sents", "tokens"] = Field(
        default="sents", description="Normalization method of the gradient."
    )
    accum_count: List[int] = Field(
        default=[1],
        description="Accumulate gradient this many times. "
        "Approximately equivalent to updating "
        "batch_size * accum_count batches at once. "
        "Recommended for transformer.",
    )
    accum_steps: List[int] = Field(default=[0], description="Steps at which accum_count values change.")
    valid_steps: PositiveInt | list[PositiveInt] = Field(
        default=10000, description="Validation interval or explicit list of update numbers."
    )
    valid_batch_size: int = Field(default=32, description="Maximum batch size for validation.")
    train_steps: int = Field(default=100000, description="Number of training steps.")
    single_pass: bool = Field(
        default=False, description="Make a single pass over the training dataset."
    )  # deprecated? (not really manageable with weighted datasets)
    early_stopping: int = Field(
        default=0,
        description="Number of validation steps without improving that " "will trigger early stop of training.",
    )
    early_stopping_criteria: str | List[str] | None = Field(
        default=None, description="Criteria to use for early stopping."
    )  # allowed values are not clear
    max_grad_norm: float = Field(
        default=5,
        description="If the norm of the gradient vector exceeds this value, "
        "renormalize it to have the norm equal to max_grad_norm.",
    )
    empty_cache_steps: int = Field(
        default=0,
        description="Every N optimizer steps, clear the active PyTorch device cache. "
        "On MPS, also clear the graph cache when supported. Disabled when set to 0.",
    )
    dropout: List[float] = Field(default=[0.3], description="Dropout probability.")
    attention_dropout: List[float] = Field(default=[0.1], description="Attention dropout probability.")
    dropout_steps: List[int] = Field(default=[0], description="Steps at which dropout changes.")
    label_smoothing: float = Field(
        default=0.0,
        description="Label smoothing value epsilon. "
        "Probability of all non-true labels will be "
        "smoothed by epsilon/(vocab_size-1). "
        "Set to 0 to turn off label smoothing. (https://arxiv.org/abs/1512.00567)",
    )
    average_decay: float = Field(
        default=0.0,
        description="Exponential moving average decay "
        "(https://en.wikipedia.org/wiki/Moving_average). "
        "Set to other than 0 (e.g. 1e-4) to activate. "
        "Similar to Marian NMT implementation "
        "(http://www.aclweb.org/anthology/P18-4020).",
    )
    average_every: int = Field(
        default=1,
        description="Step for moving average. Default is every update if average_decay is set.",
    )

    zero_out_prompt_loss: bool = Field(
        default=False,
        description="Set the prompt loss to zero. Mostly for LLM finetuning. "
        "Will be enabled only if the `insert_mask_before_placeholder` "
        "transform is applied.",
    )
    use_ckpting: List[str] = Field(
        default=[], description="Use gradient checkpointing for those modules."
    )  # validate on ["ffn", "mha", "lora"]
    update_vocab: bool = Field(
        default=False, description="Update source and target existing vocabularies."
    )  # not linked to model per se, rather to the training instance of the model

    lm_prior_model: str | None = Field(default=None, description="LM model to use to train the TM.")
    lm_prior_lambda: float = Field(default=0.0, description="LM Prior Lambda")
    lm_prior_tau: float = Field(default=1.0, description="LM Prior Tau")
    estim_loss_lambda: List[float] = Field(default=[1.0], description="Weight applied to estimator loss")
    estim_loss_lambda_steps: List[int] = Field(default=[0], description="Steps at which estimator loss lambda changes")
    adjust_corpus_weights: bool = Field(
        default=False,
        description="Adjust training corpus sampling after each bucket to target example ratios after transforms "
        "and score filtering, before batching. Each worker estimates retention independently.",
    )
    score_threshold: float = Field(default=0.68, description="Threshold to filterout data")

    # Attention entropy configuration
    log_attention_entropy: bool = Field(
        default=True, description="Whether to compute and log attention entropy during training."
    )
    attention_entropy_types: List[str] | None = Field(
        default=None,
        description="Which attention types to compute entropy for. "
        "If None, computes for all available types (e.g., ['std', 'self', 'context']).",
    )
    attention_entropy_layers: List[int] | None = Field(
        default=None,
        description="Which attention layer indices to include in entropy computation. " "If None, includes all layers.",
    )
    attention_entropy_aggregation: Literal["mean", "max", "min"] = Field(
        default="mean", description="How to aggregate attention entropy across different attention types/layers."
    )

    # RL fine-tuning configuration.
    rl_algorithm: Literal["reinforce", "dpo", "grpo", "ppo"] | None = Field(
        default=None,
        description="RL fine-tuning algorithm to use instead of standard supervised training. "
        "Use reinforce, dpo or grpo. PPO is reserved. "
        "Leave unset (None) for standard supervised (teacher-forced) training.",
    )
    dpo_beta: float = Field(
        default=0.1, gt=0, allow_inf_nan=False, description="Positive scale for the DPO preference margin."
    )
    rl_reward_metric: str | None = Field(
        default=None,
        description="Name of the scorer (see valid_metrics/scorers registry) used as the reward "
        "signal for RL training. Required for REINFORCE.",
    )
    rl_format_weight: float = Field(
        default=0, ge=0, lt=1, description="Fraction of MATH reward for a valid final #### line."
    )
    rl_baseline: Literal["batch_mean", "none"] = Field(
        default="batch_mean",
        description="Variance-reduction baseline subtracted from the reward before computing the "
        "policy-gradient loss (REINFORCE). 'batch_mean' subtracts the mean reward of the batch.",
    )
    rl_kl_coef: float = Field(
        default=0.0,
        description="Weight of the KL-divergence penalty against a frozen reference model's "
        "log-probs. 0 disables the penalty (and the reference model is not used).",
    )
    rl_reference_model: str | None = Field(
        default=None,
        description="Path to a frozen reference model checkpoint used for the KL penalty. "
        "Required only when rl_kl_coef != 0.",
    )
    rl_rollout_batch_size: int = Field(
        default=1, ge=1, description="Maximum cached GRPO samples per batch, across prompts. One uses full prefixes."
    )
    rl_reference_device: int | None = Field(
        default=None, ge=0, description="Optional CUDA index for a frozen GRPO reference."
    )
    rl_rollout_device: int | None = Field(
        default=None, ge=0, description="Optional CUDA index for a GRPO sampling replica."
    )
    rl_num_rollouts: int = Field(default=1, ge=1, description="Samples per prompt for GRPO.")
    rl_ordered_stream: bool = Field(default=False, description="Read local decoder conversation JSONL in file order.")
    rl_updates_per_group: int = Field(default=1, ge=1, description="Optimizer steps per frozen rollout group.")
    rl_group_objective: Literal["grpo", "filtered"] = Field(
        default="grpo",
        description="Loss on each rollout group. 'filtered' imitates the first full-reward sample "
        "and skips groups without one (online filtered SFT).",
    )
    rl_sft_coef: float = Field(
        default=0.0, ge=0, allow_inf_nan=False, description="Weight of per-token gold completion NLL in GRPO."
    )
    rl_clip: float = Field(default=0.2, gt=0, lt=1, description="GRPO likelihood ratio clipping radius.")
    rl_score_batch_size: int = Field(default=2, ge=1, description="Maximum GRPO responses scored per microbatch.")
    rl_gen_max_length: int = Field(default=256, ge=1, description="Maximum generation length for RL rollouts.")
    rl_gen_temperature: float = Field(default=1.0, description="Sampling temperature for RL rollouts.")
    rl_gen_top_k: int = Field(default=0, description="Top-k sampling for RL rollouts (0 disables it).")
    rl_gen_top_p: float = Field(default=0.0, description="Top-p (nucleus) sampling for RL rollouts (0 disables it).")

    @computed_field
    @cached_property
    def storage_dtype(self) -> torch.dtype:
        """
        Deduce which dtype to use for main model parameters.
        E.g. with mixed precision a copy is kept in float32.
        """
        if self.compute_dtype in [torch.float16, torch.bfloat16] and not self.use_amp:
            dtype = self.compute_dtype
            logger.info("Pure low precision training")
            logger.info("Non quantized layer compute is %s", self.compute_dtype)
        else:
            dtype = torch.float32
            if self.compute_dtype in [torch.float16, torch.bfloat16]:
                logger.info("Model weights will be float32 (torch AMP)")
                logger.info("Non quantized layer compute is %s", self.compute_dtype)
        return dtype

    @field_validator("use_ckpting", mode="after")
    @classmethod
    def checkpointing_layers(cls, field: List[str]):
        _layers = {"ffn", "mha", "lora"}
        if set(field) | _layers != _layers:
            raise ValueError(f"use_ckpting only supports these layers: {_layers}")
        return field

    # The trainer reads every schedule with ``values[0]``, so an empty list is not a
    # schedule: it means "leave this one alone", which is what an unset option does.
    # Keep reading it that way, from the default declared next to the field.
    @field_validator(
        "accum_count",
        "accum_steps",
        "dropout",
        "attention_dropout",
        "dropout_steps",
        "estim_loss_lambda",
        "estim_loss_lambda_steps",
        mode="before",
    )
    @classmethod
    def empty_schedule_keeps_the_default(cls, value, info):
        return value or cls.model_fields[info.field_name].default

    def get_model_path(self):
        # TODO: clarify this
        if self.train_from is not None:
            return self.train_from
        else:
            return self.model_path

    @model_validator(mode="after")
    def _validate_running_config(self):
        self.check_self_attn_backend()
        # self._validate_language_model_compatibilities_opts()
        if self.world_size < len(self.gpu_ranks):
            raise ValueError("parameter counts of -gpu_ranks must be less or equal than -world_size.")
        if self.world_size == len(self.gpu_ranks) and self.world_size > 0 and min(self.gpu_ranks) > 0:
            raise ValueError(
                "-gpu_ranks should have master(=0) rank unless -world_size is greater than len(gpu_ranks)."
            )

        if len(self.dropout) != len(self.dropout_steps):
            raise ValueError("Number of dropout values must match dropout_steps values")

        if len(self.attention_dropout) != len(self.dropout_steps):
            raise ValueError("Number of attention_dropout values must match dropout_steps values")

        if len(self.accum_count) != len(self.accum_steps):
            raise ValueError("Number of accum_count values must match number of accum_steps")

        if self.update_vocab:
            if not self.train_from:
                raise ValueError("-update_vocab needs -train_from option")
            if self.reset_optim not in ["states", "all"]:
                raise ValueError('-update_vocab needs -reset_optim "states" or "all"')

        if (
            "param_init" in self.model_fields_set
            and self.param_init != 0.0
            and self.param_init_method == "xavier_uniform"
        ):
            logger.warn(f"xavier_uniform initialization does not require param_init ({self.param_init})")

        if self.compute_dtype == torch.int8:
            raise ValueError("int8 compute_dtype is currently only used for inference dynamic quantization")

        if self.lora_embedding and (self.freeze_encoder or self.freeze_decoder):
            raise ValueError("Cannot use LoRa embedding with Enc/Dec-oder freezing")

        if self.rl_ordered_stream and (
            self.rl_algorithm not in (None, "reinforce", "grpo") or self.batch_type != "sents" or self.world_size != 1
        ):
            raise ValueError("Ordered SFT, REINFORCE or GRPO requires a single worker and sentence batches")
        if self.rl_rollout_device is not None and self.rl_rollout_batch_size == 1:
            raise ValueError("A rollout replica requires cached sampling")
        if self.rl_algorithm != "grpo" and self.rl_sft_coef:
            raise ValueError("rl_sft_coef requires GRPO")
        if self.rl_group_objective == "filtered" and (
            self.world_size > 1 or self.rl_reward_metric not in ("MATH", "COUNTDOWN")
        ):
            raise ValueError("The filtered objective requires a single process and MATH or COUNTDOWN reward")
        if self.rl_group_objective == "filtered" and self.rl_algorithm != "grpo":
            raise ValueError("The filtered objective requires GRPO rollouts")
        if self.rl_algorithm != "grpo" and (
            self.rl_reference_device is not None
            or self.rl_rollout_device is not None
            or self.rl_rollout_batch_size != 1
        ):
            raise ValueError("Rollout and reference placement require GRPO")
        if self.rl_algorithm == "dpo":
            if self.early_stopping > 0 and self.early_stopping_criteria is not None:
                criteria = self.early_stopping_criteria
                if isinstance(criteria, str):
                    criteria = [criteria]
                if len(criteria) != 1 or criteria[0] not in DPO_METRICS:
                    raise ValueError(
                        "DPO early stopping requires one of dpo_loss, preference_accuracy or reward_margin"
                    )
            if not self.rl_reference_model or self.batch_type != "sents" or self.rl_kl_coef or self.rl_reward_metric:
                raise ValueError("DPO requires rl_reference_model, sentence batches and no external KL or reward")
        elif self.rl_algorithm is not None:
            if self.rl_algorithm == "grpo" and self.rl_num_rollouts < 2:
                raise ValueError("GRPO needs at least two rollouts")
            if self.rl_algorithm not in ("reinforce", "grpo"):
                raise NotImplementedError(
                    f"rl_algorithm={self.rl_algorithm!r} is planned but not implemented yet. "
                    "Use reinforce, dpo or grpo."
                )
            if not self.rl_reward_metric:
                raise ValueError("rl_reward_metric must be set when rl_algorithm is set.")
            if self.rl_kl_coef != 0.0 and not self.rl_reference_model:
                raise ValueError("rl_reference_model must be set when rl_kl_coef != 0.")

        return self


TrainingConfig.model_rebuild()
