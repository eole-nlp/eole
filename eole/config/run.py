import ast
import os
import json
from typing import Dict, List, Any, Literal

from eole.config import recursive_model_fields_set
from eole.config.config import Config, get_config_dict
from eole.config.training import TrainingConfig
from eole.config.inference import InferenceConfig
from eole.config.vad import VADInferenceConfig
from eole.config.common import MiscConfig, LoggingConfig
from eole.config.models import ModelConfig, build_model_config
from eole.config.data import (
    DataConfig,
    BaseVocabConfig,
    VocabConfig,
    CorpusReadingConfig,
    NestedAllTransformsConfig,
)
from eole.transforms import get_transforms_cls
from eole.constants import TransformType
from eole.utils.logging import logger
from pydantic import Field, field_validator, model_validator
import torch


# Models below somewhat replicate prior opt behavior to facilitate transition
class TrainConfig(LoggingConfig, MiscConfig, DataConfig, VocabConfig):  # ModelConfig, TrainingConfig
    verbose: bool = Field(
        default=False,
        description="Print data loading and statistics for all process " "(default only logs the first process shard).",
    )  # not sure this still works
    model: ModelConfig | None = Field(default=None, description="Model configuration: architecture and its dimensions.")
    training: TrainingConfig | None = Field(
        default_factory=TrainingConfig,
        description="Training configuration: optimization, schedules and checkpointing.",
    )
    inference: InferenceConfig | None = Field(
        default=None,
        description="Inference settings used when the model generates during validation or scoring.",
    )

    def get_model_path(self):
        return self.training.get_model_path()

    @property
    def data_type(self):
        return self.training.data_type

    @classmethod
    def get_defaults(cls, architecture):
        return cls(
            src_vocab="dummy",
            tgt_vocab="dummy",
            data={},
            model={"architecture": architecture},
        ).model_dump()

    @field_validator("model", "training", mode="before")
    @classmethod
    def str_to_dict(cls, v) -> Dict:
        if isinstance(v, str):
            if v == "None":
                return None  # not sure about this patch to allow forcing encoder/decoder to None (e.g. LM) # noqa: E501
            try:
                w = ast.literal_eval(v)
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f"Invalid literal value: {v!r}") from exc
            return w
        return v

    @model_validator(mode="before")
    @classmethod
    def default_architecture(cls, data: Any) -> Any:
        # only enforce default "custom" if some model settings are passed
        if "model" in data.keys():
            data["model"] = cls.str_to_dict(data["model"])
            if isinstance(data.get("model", {}), dict):
                if data.get("model", {}).get("architecture", None) is None:
                    data["model"]["architecture"] = "custom"
        return data

    @model_validator(mode="after")
    def _validate_train_config(self):
        if self.model is None and self.training.train_from is None:
            raise ValueError(
                "No model architecture is configured. "
                "You should either finetune from an existing model, "
                "or specify a model configuration."
            )
        if self.n_sample != 0 and not self.save_data:
            raise ValueError("-save_data should be set if you want to save samples.")
        return self


TrainConfig.model_rebuild()


class RerankingConfig(Config):
    scorer: Literal["EOLE-COMET-KIWI", "EOLE-METRICX-QE"] = Field(
        description="Reference-free metric used to rank translation candidates."
    )
    model_path: str = Field(
        min_length=1, description="Path or repository ID of the converted quality estimation model."
    )
    batch_size: int = Field(default=8, ge=1, description="Maximum number of candidates scored per batch.")
    weight: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description="Quality weight from 0 (generation only) to 1 (quality only).",
    )
    return_n_best: int = Field(
        default=1, ge=1, description="Number of reranked candidates to return per source, up to n_best."
    )
    device: str | None = Field(
        default=None, description="Device for quality estimation, selected automatically when omitted."
    )
    compute_dtype: Literal["fp32", "fp16", "bf16"] = Field(
        default="fp32", description="Floating-point precision for quality estimation."
    )
    source_path: str | None = Field(default=None, description="Clean sources for prompted translation.")
    output_jsonl: str | None = Field(default=None, description="Write all candidates with original ranks and scores.")


class AlignmentConfig(Config):
    """Optional reference aligner, independent of the transcription model."""

    model_path: str = Field(
        min_length=1, description="Local converted Eole checkpoint with reference alignment support."
    )


class VADConfig(VADInferenceConfig):
    """Voice activity detector and speech boundary settings."""

    detector: Literal["silero"] = Field(default="silero", description="Frame-level voice activity detector.")
    model_path: str = Field(min_length=1, description="Local detector directory or Hugging Face model ID.")
    revision: str | None = Field(default=None, description="Full Hugging Face commit SHA for the detector.")
    max_merge_gap_ms: int = Field(default=2000, ge=0, description="Longest pause in ms to retain in one speech window.")

    @model_validator(mode="after")
    def _validate_revision(self):
        if self.revision is not None:
            from eole.models.hf_resolver import is_hf_model_id, validate_revision

            validate_revision(self.revision)
            if not is_hf_model_id(self.model_path):
                raise ValueError("vad.revision requires a Hugging Face model ID in vad.model_path")
        return self

    def speech_overrides(self):
        """Only explicit speech boundary settings override the detector's defaults."""
        return self.model_dump(include=set(VADInferenceConfig.model_fields), exclude_unset=True)


class PredictConfig(
    CorpusReadingConfig,
    InferenceConfig,
    LoggingConfig,
    MiscConfig,
):
    bos_token: str | None = Field(default=None, description="Beginning-of-sequence token supplied to chat templates.")
    eos_token: str | None = Field(default=None, description="End-of-sequence token supplied to chat templates.")
    transforms: List[str] | None = Field(default=[], description="Transforms applied to the input before decoding.")
    transforms_configs: NestedAllTransformsConfig | None = Field(
        default_factory=NestedAllTransformsConfig,
        description="Settings of each transform, keyed by transform name.",
    )
    # predict does not inherit BaseVocabConfig, but it must know whether the checkpoint
    # shares src/tgt vocabularies to rebuild them (see `_update_with_model_config`).
    share_vocab: bool = Field(default=False, description="Share source and target vocabulary.")
    _all_transform: List[str] | None = None  # might be a cleaner way to do this
    src_subword_vocab: str | None = Field(
        default=None, description="Path to the subword vocabulary file used by the CT2 inference engine."
    )
    model: ModelConfig | None = Field(
        default=None,
        description="Model configuration, read from the checkpoint or the HuggingFace config when omitted.",
    )
    model_path: str | List[str] = Field(
        description="Path to model .pt file(s). "
        "Multiple models can be specified for ensemble decoding. "
        "Also accepts a HuggingFace model ID (e.g. ``org/model-name``) to run "
        "inference directly without a prior conversion step."
    )  # some specific (mapping to "models") in legacy code, need to investigate
    revision: str | None = Field(
        default=None,
        description="Full Hugging Face commit SHA for a single remote Eole or Transformers model.",
    )
    hf_token: str | None = Field(
        default=None,
        description="HuggingFace access token for gated or private models. "
        "Used for Hugging Face IDs in ``model_path`` and ``vad.model_path``.",
    )
    vad: VADConfig | None = Field(
        default=None, description="VAD model directory, Hugging Face model ID or JSON configuration."
    )
    alignment: AlignmentConfig | None = Field(
        default=None, description="Local speech aligner directory or JSON configuration. Omit for native word timing."
    )
    reranking: RerankingConfig | None = Field(default=None, description="Quality estimation for file predictions.")
    src: str = Field(description="Source file to decode (one line per sequence).")
    tgt: str | None = Field(
        default=None,
        description="True target sequences, useful for scoring or prefix decoding.",
    )
    ref: str | None = Field(
        default=None,
        description="Reference target sequences for reference-based scoring models.",
    )
    score_level: Literal["segment", "system"] = Field(
        default="segment",
        description="Score output granularity for scorer predictors: segment scores or one aggregate system score.",
    )
    tgt_file_prefix: bool = Field(default=False, description="Generate predictions using provided tgt as prefix.")
    output: str = Field(
        default="pred.txt",
        description="Path to output the predictions (each line will be the decoded sequence).",
    )
    engine: str = Field(
        default="eole",
        description="engine to run inference: eole or ct2",
    )

    @field_validator("vad", mode="before")
    @classmethod
    def _parse_vad(cls, value):
        if not isinstance(value, str):
            return value
        value = value.strip()
        if value.startswith("{"):
            return VADConfig.model_validate_json(value)
        return {"model_path": value}

    @field_validator("alignment", mode="before")
    @classmethod
    def _parse_alignment(cls, value):
        if not isinstance(value, str):
            return value
        value = value.strip()
        if value.startswith("{"):
            return AlignmentConfig.model_validate_json(value)
        return {"model_path": value}

    @field_validator("share_vocab", mode="before")
    @classmethod
    def _null_share_vocab_is_false(cls, value):
        """Keep accepting the ``share_vocab: null`` that existing config files carry.

        This field used to be declared ``bool | None`` here, so a YAML file written
        against it can hold an explicit null. Such a value never reached the code as
        a third state (it was falsy, and a checkpoint config overrides it anyway), so
        it is read as ``False`` rather than rejected.
        """
        return False if value is None else value

    @model_validator(mode="after")
    def _validate_predict_config(self):
        if self.revision is not None:
            from eole.models.hf_resolver import is_hf_model_id, validate_revision

            validate_revision(self.revision)
            if self.engine != "eole" or len(self.model_path) != 1 or not is_hf_model_id(self.model_path[0]):
                raise ValueError("revision requires one Hugging Face model ID with engine=eole")
        # Not sure we want to call this at every validation
        self._update_with_model_config()
        self.check_self_attn_backend()
        if self.cpu_backend == "onednn" and (
            self.engine != "eole" or self.gpu_ranks or self.compute_dtype != torch.float32
        ):
            raise ValueError("cpu_backend=onednn requires engine=eole, empty gpu_ranks and compute_dtype=fp32")
        if self.vad_mode != "none" and self.vad is None:
            raise ValueError("vad_mode requires a detector configured with vad.model_path.")
        if self.vad is not None and (
            self.engine != "eole"
            or self.data_type != "audio"
            or (self.model and self.model.architecture not in ("whisper", "cohere_asr_v2"))
        ):
            raise ValueError(
                "Voice activity detection requires Whisper or Cohere Transcribe with engine=eole and data_type=audio."
            )
        if self.alignment is not None:
            if (
                self.engine != "eole"
                or self.data_type != "audio"
                or (self.model and getattr(self.model.encoder, "data_type", None) != "audio")
            ):
                raise ValueError("alignment requires a speech model with engine=eole and data_type=audio.")
            if self.task == "translate" and self.timestamps in ("word", "both"):
                raise ValueError("External alignment cannot align translated text to source audio.")
        if self.reranking:
            if self.reranking.return_n_best > self.n_best:
                raise ValueError("reranking.return_n_best exceeds n_best")
            if self.world_size > 1 or self.report_align:
                raise ValueError("Reranking requires single-process prediction without alignment annotations")
        # TODO: do we really need this _all_transform?
        if self._all_transform is None:
            self._all_transform = self.transforms
        if torch.cuda.is_available() and len(self.gpu_ranks) == 0:
            logger.warning("You have a CUDA device, should run with -gpu_ranks")
        return self

    def _resolve_model_compute_dtype(self, config_dict, model_config=None, training_config=None):
        if "compute_dtype" in self.model_fields_set:
            return self.compute_dtype
        if (
            getattr(model_config, "architecture", None) == "transformer_encoder_scorer"
            and getattr(model_config, "scoring_type", None) == "comet"
        ):
            return torch.float16
        if training_config is not None:
            return training_config.compute_dtype
        return self.compute_dtype

    def _update_with_model_config(self):
        # Note: in case of ensemble decoding, grabbing the first model's
        # config and artifacts by default

        # When model_path is a HuggingFace model ID (no local directory yet),
        # skip the local-config loading entirely.  All config/vocab/weight
        # loading will happen later inside load_hf_model() at inference time.
        # Use the same detection logic as is_hf_model_id() in eole.models.hf_resolver.
        first_path = self.model_path[0]
        if (
            not os.path.isabs(first_path)
            and not first_path.startswith(".")
            and "/" in first_path
            and not os.path.exists(first_path)
        ):
            return

        os.environ["MODEL_PATH"] = first_path
        config_path = os.path.join(first_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                config_dict = json.loads(os.path.expandvars(f.read()))
        else:
            config_dict = {}
        from eole.models.hf_resolver import is_hf_model_directory

        if is_hf_model_directory(first_path, config=config_dict):
            return
        # Filter out Train transforms
        transforms = config_dict.get("transforms", [])
        transforms_cls = get_transforms_cls(transforms)
        transforms = [t for t in transforms if transforms_cls[t].type != TransformType.Train]

        if os.path.exists(config_path) and "model" not in self.model_fields_set:
            # logic from models.BaseModel.inference_logic
            model_config = build_model_config(config_dict.get("model", {}))
            training_config = TrainingConfig(**config_dict.get("training", {}))
            training_config.world_size = self.world_size
            training_config.gpu_ranks = self.gpu_ranks
            # retrieve share_vocab from checkpoint config
            self.__dict__["share_vocab"] = config_dict.get("share_vocab", False)
            # retrieve precision from checkpoint config if not explicitly set
            if "compute_dtype" not in self.model_fields_set:
                self.compute_dtype = self._resolve_model_compute_dtype(config_dict, model_config, training_config)
            # quant logic, might be better elsewhere
            if hasattr(training_config, "quant_type") and training_config.quant_type in [
                "awq_gemm",
                "awq_gemv",
            ]:
                if (
                    hasattr(self, "quant_type")
                    and self.quant_type != ""
                    and self.quant_type != training_config.quant_type
                ):
                    raise ValueError("Model is a awq quantized model, cannot overwrite with another quant method")
                self.update(quant_type=training_config.quant_type)
            elif self.quant_type == "" and training_config.quant_type != "":
                self.update(
                    quant_layers=training_config.quant_layers,
                    quant_type=training_config.quant_type,
                    autoround_packing_format=training_config.autoround_packing_format,
                    autoround_sym=training_config.autoround_sym,
                    quant_exclude_modules=training_config.quant_exclude_modules,
                    w_bit=training_config.w_bit,
                    group_size=training_config.group_size,
                )

            self.update(
                model=model_config,
            )

        update_dict = {}
        if "transforms" not in self.model_fields_set:
            update_dict["transforms"] = transforms
            update_dict["_all_transform"] = transforms
        if "transforms_configs" not in self.model_fields_set:
            update_dict["transforms_configs"] = NestedAllTransformsConfig(**config_dict.get("transforms_configs", {}))
        else:
            # merge model transforms_configs with explicitly set config
            # useful for cases like prefix/suffix that might not be set in the checkpoint
            transforms_configs = recursive_model_fields_set(self.transforms_configs)
            transforms_configs.update(config_dict.get("transforms_configs", {}))
            update_dict["transforms_configs"] = NestedAllTransformsConfig(**transforms_configs)
        for key in ("bos_token", "eos_token"):
            if key in config_dict and key not in self.model_fields_set:
                update_dict[key] = config_dict[key]
        # Only the operator may select auxiliary speech models.
        for key, value in (config_dict.get("inference") or {}).items():
            if key not in self.model_fields_set and key not in ("vad", "vad_mode", "alignment"):
                update_dict[key] = value
        self.update(**update_dict)


PredictConfig.model_rebuild()


class BuildVocabConfig(DataConfig, MiscConfig, BaseVocabConfig):  # , AllTransformsConfig):

    model_config = get_config_dict()
    model_config["extra"] = "ignore"

    # some specific items related to build_vocab_only flag
    dump_samples: bool = Field(
        default=False,
        description="Dump samples when building vocabulary. " "Warning: this may slow down the process.",
    )
    num_threads: int = Field(default=1, description="Number of parallel threads to build the vocabulary.")
    learn_subwords: bool = Field(
        default=False,
        description="Learn subwords (based on defined transforms) prior to building vocabulary.",
    )
    learn_subwords_size: int = Field(default=32000, description="Number of subwords operations to learn.")
    vocab_sample_queue_size: int = Field(default=20, description="Size of queues used for dumping samples.")
    # Building a vocabulary only needs a sample of each corpus, whereas training saves
    # samples only on demand: hence the different default than DataConfig.n_sample.
    n_sample: int = Field(
        default=5000,
        description="Number of transformed samples per corpus to use to build the vocabulary. "
        "Set to -1 to use the full corpora.",
    )

    # We might want to validate that we have onmt_tokenize transform if learn_subwords...
    @model_validator(mode="after")
    def _validate_build_vocab_config(self):
        if self.learn_subwords:
            if "onmt_tokenize" not in self.transforms:
                raise ValueError("The onmt_tokenizer transform should be set and configured to enable learn_subwords.")
