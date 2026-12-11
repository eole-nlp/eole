import torch
from typing import Any, Dict, List, Literal, Union
from pydantic import Field, PrivateAttr, field_validator
from importlib import import_module
from eole.config.config import Config, get_config_dict
from eole.constants import TORCH_DTYPES

# from eole.utils.logging import logger


def cuda_capability():
    """Return the ``(major, minor)`` capability of the current CUDA device, or ``None``.

    Configuration is validated in environments that have no usable GPU at all:
    ``--check-config`` on a machine without a driver, a container that exposes a
    device count but cannot open the device, a CPU-only torch build. Torch raises
    ``RuntimeError`` from ``get_device_capability`` in exactly those cases, so
    every failure mode has to mean "no CUDA" here rather than escape as a
    validation error.
    """
    if torch.version.cuda is None:  # CPU-only build
        return None
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            return None
        return torch.cuda.get_device_capability()
    except (ImportError, RuntimeError, AssertionError):
        return None


def flash_attn_available():
    """True when the installed flash-attn exports the entry point eole calls."""
    try:
        return hasattr(import_module("flash_attn"), "flash_attn_func")
    except ImportError:
        return False


class DistributedConfig(Config):
    gpu_ranks: List[int] = Field(default=[], description="List of ranks for each process.")
    world_size: int = Field(default=1, description="Total number of distributed processes.")
    parallel_mode: Literal["data_parallel", "tensor_parallel"] = Field(
        default="data_parallel", description="Distributed mode."
    )
    gpu_backend: str = Field(default="nccl", description="Type of torch distributed backend.")
    gpu_verbose_level: int = Field(default=0, description="Gives more info on each process per GPU.")
    master_ip: str = Field(default="localhost", description="IP of master for torch.distributed training.")
    master_port: int = Field(default=10000, description="Port of master for torch.distributed training.")
    timeout: int = Field(default=60, description="Timeout for one GPU to wait for the others.")

    @property
    def parallel_gpu(self) -> int:  # converted to a `property` by `computed_field`
        return self.world_size if self.parallel_mode == "tensor_parallel" else 1

    # This could be a good idea, but requires more safeguards, e.g. for inference
    # @model_validator(mode="after")
    # def _validate_distributed_config(self):
    #     if torch.cuda.is_available() and "gpu_ranks" not in self.model_fields_set:
    #         logger.warning(
    #             "GPUs detected, using them all. "
    #             "Explicitly set gpu_ranks/world_size to change this behaviour.")
    #         num_gpus = torch.cuda.device_count()
    #         self.world_size = num_gpus
    #         self.gpu_ranks = list(range(num_gpus))
    #     return self


class LoRaConfig(Config):
    lora_layers: List[str] = Field(
        default=[],
        description="List of layers to be replaced by LoRa layers. "
        "E.g. ['linear_values', 'linear_query'] "
        "(§4.2 in https://arxiv.org/abs/2106.09685)",
    )  # validate against existing layers?
    lora_embedding: bool = Field(default=False, description="Replace embeddings with LoRa Embeddings (§5.1)")
    lora_rank: int = Field(default=2, description="r=2 successfully tested with NLLB-200 3.3B")
    lora_alpha: int = Field(default=1, description="§4.1 https://arxiv.org/abs/2106.09685")
    lora_dropout: float = Field(
        default=0.0, description="Rule of thumb: same value as in main model."
    )  # should probably be in TrainingConfig in fine to be coherent with dropout/attention_dropout


class QuantizeConfig(Config):
    # Quantization related options (previously in MiscConfig)
    quant_layers: List[str] = Field(
        default=[],
        description="Modules to quantize: bare leaf names, exact model-root paths, or shell-style glob patterns.",
    )  # validate against list of layers names ?
    quant_type: Literal["", "bnb_8bit", "bnb_FP4", "bnb_NF4", "awq_gemm", "awq_gemv", "autoround", "gguf", "nvfp4"] = (
        Field(default="", description="Type of compression.")
    )
    w_bit: int = Field(default=4, description="W_bit quantization")  # single authorized value for now actually
    group_size: int = Field(default=128, description="Group size quantization.")  # same
    autoround_packing_format: str = Field(
        default="auto_round:auto_gptq",
        description="AutoRound packing format (from quantization_config.packing_format). "
        "Determines whether qzeros use GPTQ-style (zeros-1) packing. "
        "Use 'auto_round:auto_gptq' for GPTQ-format (default), or 'auto_round' for direct zero-point.",
    )
    autoround_sym: bool = Field(
        default=True,
        description="AutoRound symmetric quantization flag (from quantization_config.sym). "
        "Required to select the Marlin CUDA backend, which only supports symmetric quantization.",
    )
    quant_exclude_modules: List[str] = Field(
        default=[],
        description="Excluded module names, model-root paths, or glob patterns. Excluded parents skip their subtrees, "
        "even if child layers appear in quant_layers. Used for AutoRound models where some parent "
        "modules (e.g. shared_experts in MoE) were kept in fp16 during quantization.",
    )


class MiscConfig(Config):
    # Some opts not super sure where to put
    # Seed stuff
    seed: int = Field(
        default=-1,
        description="Set random seed used for better reproducibility between experiments.",
    )


class LoggingConfig(Config):
    log_file: str = Field(default="", description="Output logs to a file under this path.")
    # some "observability" stuff
    report_every: int = Field(default=50, description="Print stats at this interval (in steps).")
    valid_metrics: List[str] = Field(
        default=[], description="List of names of additional validation metrics."
    )  # should probably be validated properly (or in some registry/enum)
    scorer_modules: List[str] = Field(
        default=[], description="Python modules to import for custom scorer registration."
    )
    scorer_configs: Dict[str, Any] = Field(
        default_factory=dict, description="Namespaced configuration for custom validation scorers."
    )
    wer_normalize: str = Field(
        default="none",
        description="WER normalization mode: none, lowercase, whisper_en, whisper_basic.",
    )
    comet_model: str | None = Field(
        default=None,
        description=(
            "COMET model name or local path to use for COMET/COMET-KIWI scoring. "
            "Defaults to Unbabel/wmt22-comet-da for COMET, "
            "Unbabel/wmt22-cometkiwi-da for COMET-KIWI, "
            "eole-nlp/wmt22-comet-da-eole-fp16 for EOLE-COMET, "
            "eole-nlp/wmt23-cometkiwi-da-xl-eole-fp16 for EOLE-COMET-KIWI, and "
            "and eole-nlp/xcomet-xl-eole-fp16 for EOLE-XCOMET when not set."
        ),
    )
    comet_batch_size: int = Field(
        default=64,
        description="Batch size used when running COMET/COMET-KIWI scoring.",
    )
    comet_device: str | None = Field(
        default=None,
        description=(
            "Device used for COMET/EOLE-COMET scoring (for example: 'cpu', 'mps', 'cuda', 'cuda:0'). "
            "When unset, EOLE picks cuda, then mps, then cpu."
        ),
    )
    comet_compute_dtype: Literal["fp32", "fp16", "bf16"] = Field(
        default="fp16",
        description="Compute dtype used for COMET/EOLE-COMET scoring.",
    )
    metricx_model: str | None = Field(
        default=None,
        description=(
            "MetricX model name or local path to use for EOLE-METRICX scoring. "
            "Defaults to eole-nlp/metricx-24-hybrid-large-v2p6-eole."
        ),
    )
    metricx_batch_size: int = Field(default=8, description="Batch size used when running EOLE-METRICX scoring.")
    metricx_device: str | None = Field(
        default=None,
        description="Device used for EOLE-METRICX scoring (for example: 'cpu', 'mps', 'cuda', 'cuda:0').",
    )
    metricx_compute_dtype: Literal["fp32", "fp16", "bf16"] = Field(
        default="fp32",
        description=(
            "Compute dtype used when loading EOLE-METRICX validation scorers. "
            "Defaults to fp32 for stable validation; use bf16 explicitly for CUDA speed/memory."
        ),
    )
    metricx_replace_newline_sentinel: bool = Field(
        default=True,
        description=(
            "Replace EOLE's internal newline sentinel with a real newline before EOLE-METRICX tokenization. "
            "Disable for native MetricX/paper-score parity on literal input files."
        ),
    )
    scoring_debug: bool = Field(default=False, description="Dump src/ref/pred of the current batch.")
    dump_preds: str | None = Field(default=None, description="Folder to dump predictions to.")
    tensorboard: bool = Field(default=False, description="Use tensorboard for visualization during training.")
    tensorboard_log_dir: str = Field(
        default="runs/eole",
        description="Log directory for tensorboard (also the name of the run).",
    )
    tensorboard_log_dir_dated: str | None = Field(
        default=None,
        description="Dated run directory under ``tensorboard_log_dir``. Filled in by the report manager.",
    )
    trackio: bool = Field(default=False, description="Use trackio for experiment tracking during training.")
    trackio_project: str = Field(default="eole", description="Trackio project name.")
    trackio_run_name: str | None = Field(default=None, description="Trackio run name. Auto-generated if not set.")
    trackio_space_id: str | None = Field(
        default=None,
        description="HuggingFace Space ID for remote trackio dashboard (e.g. 'username/space_id').",
    )
    trackio_bucket_id: str | None = Field(
        default=None,
        description="HuggingFace Bucket ID for metric persistence.",
    )
    trackio_group: str | None = Field(default=None, description="Trackio group to organize related runs together.")
    trackio_auto_log_cpu: bool | None = Field(
        default=None,
        description="Log CPU/RAM/disk/network/sensor metrics. None = auto-detect (requires psutil).",
    )
    trackio_auto_log_gpu: bool | None = Field(
        default=None,
        description="Log GPU metrics. None = auto-detect (requires nvidia-ml-py or psutil for Apple Silicon).",
    )
    trackio_system_log_interval: float = Field(
        default=10.0,
        gt=0,
        description="Interval in seconds between automatic system (CPU/GPU) metric logs.",
    )
    trackio_log_config_artifact: bool = Field(
        default=True, description="Upload the run config as a file artifact against the trackio run."
    )
    # Path of the YAML file this config was built from (see RunBin.build_config).
    _config_file: str | None = PrivateAttr(default=None)


class RunningConfig(DistributedConfig):
    """
    Should be used as base class for Training/Inference at some point,
    factorizing common stuff like batch_size etc.
    """

    model_config = get_config_dict()
    model_config["arbitrary_types_allowed"] = True  # to allow torch.dtype

    model_path: str = Field(
        default="model",
        description="Path to directory containing all model components.",
    )
    self_attn_backend: Literal["flash", "pytorch"] = Field(
        default="flash",
        description="Self-attention backend.",
    )
    compute_dtype: Union[Literal["fp32", "fp16", "int8", "bf16"], torch.dtype] = Field(
        default=torch.float32,
        description="Compute dtype (precision) to use for main compute. "
        "Some parameters might have other dtypes for specific cases "
        "(e.g. torch.amp -- See eole.config.training.TrainingConfig.storage_dtype) "
        "fp32 to force slow fp16 model on gtx1080, "
        "int8 to enable pytorch native 8-bit quantization (cpu only).",
    )
    torch_compile: bool = Field(default=False, description="Use torch.compile with dynamic=True.")

    @field_validator("compute_dtype", mode="before")
    @classmethod
    def validate_compute_dtype(cls, v: Union[str, torch.dtype]) -> torch.dtype:
        if isinstance(v, str):
            if v in TORCH_DTYPES:
                return TORCH_DTYPES[v]
            else:
                raise ValueError(f"Invalid compute_dtype value: {v}")
        return v

    def check_self_attn_backend(self):
        # Only consult the driver when flash-attention is actually a candidate,
        # so an fp32 or explicitly torch-backed configuration stays offline.
        if (
            self.self_attn_backend == "flash"
            and self.compute_dtype in [torch.float16, torch.bfloat16]
            and self.flash_attention_usable()
        ):
            return
        self.__dict__["self_attn_backend"] = "pytorch"

    def flash_attention_usable(self):
        # Check the library before the driver: probing CUDA initializes the
        # context, which an installation without flash-attn never needs.
        if not flash_attn_available():
            return False
        capability = cuda_capability()
        return capability is not None and capability[0] >= 8
