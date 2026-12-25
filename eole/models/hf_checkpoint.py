"""Shared Hugging Face checkpoint lookup, reading, and source shard planning."""

import configparser
import json
import math
import os
from dataclasses import dataclass, field, fields
from functools import cached_property
from typing import Optional

import huggingface_hub
import safetensors
import torch
from huggingface_hub import hf_hub_download, utils

from eole.utils.logging import logger
from eole.models.hf_compressed_checkpoint import (
    CompressedCheckpoint,
    FloatCheckpoint,
    ModelOptCheckpoint,
    PackedCheckpoint,
)
from eole.models.hf_config import (
    modelopt_fp8_targets,
    validate_config,
    validate_float_config,
    validate_modelopt_config,
)
from eole.models.hf_mappings import KEY_MAPS, MODEL_OVERRIDES


@dataclass
class HuggingfaceFiles:
    """
    Helper class to centralize HF files and config processing.
    """

    model_dir: str
    token: str
    # files retrieved from the hub
    config_path: str
    tokenizer_config_json: str
    generation_config_json: Optional[str] = None
    tokenizer_model: Optional[str] = None
    tokenizer_json: Optional[str] = None
    wmap_path: Optional[str] = None
    model_path: Optional[str] = None
    extra_model_paths: list[str] = field(default_factory=list)
    special_tokens_json: Optional[str] = None
    chat_template_jinja_path: Optional[str] = None
    dspark_path: Optional[str] = None
    processor_config_json: Optional[str] = None
    alignment_tokenizer_json: Optional[str] = None
    revision: Optional[str] = None

    # Unified dictionary to cache loaded files
    _loaded_files: dict = field(default_factory=dict, init=False)
    _checkpoints: dict = field(default_factory=dict, init=False)
    _tensor_readers: dict = field(default_factory=dict, init=False)

    @classmethod
    def fetch(cls, args, mode="local", *, include_dspark=False):
        """
        Factory method to fetch files either locally or from the HuggingFace Hub.

        Args:
            args: Namespace containing model_dir, token, output, etc.
            mode: Either 'local' or 'hub', determines the source of the files.
            include_dspark: Fetch the separate Inkling drafter for weight conversion.

        Returns:
            HuggingfaceFiles instance with all paths populated.
        """

        from eole.models.hf_resolver import validate_revision

        revision = validate_revision(getattr(args, "revision", None))
        if os.path.exists(args.model_dir):
            if revision:
                raise ValueError("revision requires a Hugging Face model ID")
            mode = "local"
        else:
            mode = "hub"

        def get_local_path(file_name, required=False):
            """Helper to check if a file exists in the model directory."""
            path = os.path.join(args.model_dir, file_name)
            if os.path.exists(path):
                return path
            if required:
                raise FileNotFoundError(f"Required file '{file_name}' is missing locally.")
            return None

        def download_file_from_hub(file_name, required=True):
            """Helper to download a file from the HuggingFace Hub."""
            try:
                return hf_hub_download(
                    repo_id=args.model_dir,
                    filename=file_name,
                    token=args.token,
                    revision=revision,
                    # Keep source weights in the HF cache, not the converted output.
                    local_dir=None if file_name.endswith((".safetensors", ".bin")) else args.output,
                )
            except utils.EntryNotFoundError:
                if required:
                    raise utils.EntryNotFoundError(f"Required file '{file_name}' is missing from the repository.")
                return None

        get_file_fn = get_local_path if mode == "local" else download_file_from_hub

        os.makedirs(args.output, exist_ok=True)  # Ensure output directory exists

        # Fetch required and optional files
        paths = {
            "config_path": get_file_fn("config.json", required=True),
            "tokenizer_config_json": get_file_fn("tokenizer_config.json", required=True),
            "generation_config_json": get_file_fn("generation_config.json", required=False),
            "tokenizer_model": get_file_fn("tokenizer.model", required=False)
            or get_file_fn("sentencepiece.bpe.model", required=False),
            "tokenizer_json": get_file_fn("tokenizer.json", required=False),
            "wmap_path": get_file_fn("model.safetensors.index.json", required=False)
            or get_file_fn("pytorch_model.bin.index.json", required=False),
            "model_path": get_file_fn("model.safetensors", required=False)
            or get_file_fn("pytorch_model.bin", required=False),
            # AutoRound writes tensors which do not fit in its primary checkpoint
            # to this companion file, without creating a safetensors index.
            "extra_model_paths": [
                path for path in [get_file_fn("model_extra_tensors.safetensors", required=False)] if path is not None
            ],
            "special_tokens_json": get_file_fn("special_tokens_map.json", required=False),
            "chat_template_jinja_path": get_file_fn("chat_template.jinja", required=False),
        }

        if paths["tokenizer_json"] is None and paths["tokenizer_model"] is None:
            compatible = get_file_fn("tokenizer-compat/tokenizer.json", required=False)
            if compatible:
                paths["tokenizer_json"] = compatible
                compatibility_config = get_file_fn("tokenizer-compat/tokenizer_config.json", required=False)
                if compatibility_config:
                    paths["tokenizer_config_json"] = compatibility_config
                if paths["chat_template_jinja_path"] is None:
                    paths["chat_template_jinja_path"] = get_file_fn(
                        "tokenizer-compat/chat_template.jinja", required=False
                    )

        hf = cls(**paths, model_dir=args.model_dir, token=args.token, revision=revision)
        config = hf.config or {}
        if include_dspark and config.get("model_type") == "inkling2_loop" and config.get("mtp_config"):
            hf.dspark_path = get_file_fn("mtp.safetensors", required=False)
        if config.get("architectures") and "processor_from_hf" in MODEL_OVERRIDES.get(hf.arch, {}):
            hf.processor_config_json = get_file_fn("processor_config.json", required=True)
            if config.get("alignment_head_config"):
                hf.alignment_tokenizer_json = get_file_fn("alignment_tokenizer/tokenizer.json", required=True)
        return hf

    def _get_file_content(self, file_attr):
        """Combined method to load and cache file contents."""
        file_path = getattr(self, file_attr, None)
        if not file_path or not os.path.exists(file_path):
            return None

        if file_path in self._loaded_files:
            return self._loaded_files[file_path]

        with open(file_path, encoding="utf-8") as f:
            content = json.load(f) if file_path.endswith(".json") else f.read()

        self._loaded_files[file_path] = content
        return content

    def __getattr__(self, name):
        """Generic attribute getter for file contents."""
        file_fields = {field.name for field in fields(self)}
        if f"{name}_json" in file_fields:
            return self._get_file_content(f"{name}_json")
        elif f"{name}_path" in file_fields:
            return self._get_file_content(f"{name}_path")
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    @property
    def arch(self):
        return self.config["architectures"][0]

    @property
    def vocab_size(self):
        config = self.config.get("text_config", self.config)
        if "vocab_size" in config:
            return config["vocab_size"]
        tokenizer = self.tokenizer
        if tokenizer:
            max_added_tokens = max([token["id"] for token in tokenizer["added_tokens"]])
            max_tokens = max([token_id for token_id in tokenizer["model"]["vocab"].values()])
            return max(max_added_tokens, max_tokens)
        raise NotImplementedError("Vocabulary size could not be determined.")

    @cached_property
    def gemma3_weights(self):
        """Resolve the SigLIP layout per checkpoint, including indexed shards."""
        mappings = KEY_MAPS[self.arch]
        keys = self.source_keys()
        if (
            mappings["encoder.patch_conv.weight"] in keys
            or "vision_tower.embeddings.patch_embedding.weight" not in keys
        ):
            return mappings
        # Some Transformers exports omit the nested vision_model module.
        return {
            target: (
                source.replace("vision_tower.vision_model.", "vision_tower.", 1) if isinstance(source, str) else source
            )
            for target, source in mappings.items()
        }

    @property
    def encoder_layer_prefix(self):
        if self.arch == "Gemma3ForConditionalGeneration":
            return self.gemma3_weights["encoder_layer_prefix"]
        return KEY_MAPS[self.arch].get("encoder_layer_prefix", None)

    @property
    def encoder_sam_layer_prefix(self):
        return KEY_MAPS[self.arch].get("encoder_sam_layer_prefix", None)

    @property
    def decoder_layer_prefix(self):
        return KEY_MAPS[self.arch].get("decoder_layer_prefix", None)

    @property
    def mtp_layer_prefix(self):
        # Recent Qwen3.5 checkpoints place MTP at ``mtp.layers.0``, either
        # indexed or in a companion file, rather than appending decoder layers.
        if self.wmap_path and any(key.startswith("mtp.layers.") for key in self.wmap["weight_map"]):
            return "mtp.layers."
        paths = self.extra_model_paths if self.wmap_path else self.model_paths
        for checkpoint_path in paths:
            checkpoint = self.get_load_ckpt(*os.path.split(checkpoint_path))
            if isinstance(checkpoint, dict):
                keys = checkpoint.keys()
            else:
                with safetensors.safe_open(checkpoint, framework="pt", device="cpu") as f:
                    keys = f.keys()
            if any(key.startswith("mtp.layers.") for key in keys):
                return "mtp.layers."
        return KEY_MAPS[self.arch].get("mtp_layer_prefix", None)

    @property
    def base_dir(self):
        return os.path.split(self.wmap_path)[0]

    @property
    def model_paths(self):
        """Return all unindexed checkpoint files, in lookup order."""
        return [path for path in [self.model_path, *self.extra_model_paths] if path is not None]

    def _get_raw_ckpt(self, dir_path, file_path):
        # A converter output directory can contain shards left by a different
        # revision. Fetch indexed source weights from the pinned Hub cache.
        pinned_shard = self.revision and self.wmap_path and dir_path == self.base_dir
        if not pinned_shard and os.path.exists(os.path.join(dir_path, file_path)):
            ckpt_path = os.path.join(dir_path, file_path)
        else:
            try:
                ckpt_path = huggingface_hub.hf_hub_download(
                    repo_id=self.model_dir,
                    filename=file_path,
                    token=self.token,
                    revision=self.revision,
                )
            except huggingface_hub.utils.EntryNotFoundError:
                raise huggingface_hub.utils.EntryNotFoundError("Checkpoint not found on the hub")
            except PermissionError:
                if self.revision:
                    raise
                ckpt_path = os.path.join(dir_path, file_path)
        if ckpt_path[-4:] == ".bin":
            checkpoint = torch.load(ckpt_path, map_location=torch.device("cpu"))
        else:
            checkpoint = ckpt_path

        return checkpoint

    def _checkpoint_reader(self, dir_path, file_path):
        path = os.path.join(dir_path, file_path)
        if path not in self._tensor_readers:
            checkpoint = self._get_raw_ckpt(dir_path, file_path)
            self._tensor_readers[path] = (
                checkpoint
                if isinstance(checkpoint, dict)
                else safetensors.safe_open(checkpoint, framework="pt", device="cpu")
            )
        return self._tensor_readers[path]

    def get_load_ckpt(self, dir_path, file_path):
        path = os.path.join(dir_path, file_path)
        if path not in self._checkpoints:
            self._checkpoints[path] = self._build_checkpoint(dir_path, file_path)
        return self._checkpoints[path]

    def _build_checkpoint(self, dir_path, file_path):
        quant = self.config.get(
            "quantization_config", self.config.get("text_config", {}).get("quantization_config", {})
        )
        # This checkpoint stores already-packed expert buffers, with their original
        # tensor names, so it bypasses the quantisation parsing entirely.
        if self.config.get("model_type") == "inkling2_loop":
            return self._get_raw_ckpt(dir_path, file_path)
        modelopt = quant.get("quant_method") == "modelopt"
        if quant.get("quant_method") != "compressed-tensors" and not modelopt:
            return self._get_raw_ckpt(dir_path, file_path)
        floating = quant.get("format") == "mixed-precision" or modelopt
        if modelopt:
            validate_modelopt_config(quant)
        elif floating:
            validate_float_config(quant)
        else:
            group_size = validate_config(quant)
        checkpoint = self._checkpoint_reader(dir_path, file_path)
        keys = set(checkpoint.keys())

        def read_tensor(key):
            # Compression metadata may live in a different source shard.
            if self.wmap_path and key in self.wmap["weight_map"]:
                source = self._checkpoint_reader(self.base_dir, self.wmap["weight_map"][key])
            else:
                source = checkpoint
            if isinstance(source, dict):
                return source.get(key)
            return source.get_tensor(key) if source is not checkpoint or key in keys else None

        if modelopt:
            return ModelOptCheckpoint(
                keys, read_tensor, self.wmap["weight_map"] if self.wmap_path else None, modelopt_fp8_targets(quant)
            )
        return (
            FloatCheckpoint(keys, read_tensor, self.wmap["weight_map"] if self.wmap_path else None)
            if floating
            else PackedCheckpoint(keys, read_tensor, group_size)
        )

    def checkpoint(self, ckpt):
        if self.wmap_path:
            checkpoint = self.get_load_ckpt(self.base_dir, ckpt)
        else:
            checkpoint = self.get_load_ckpt(*os.path.split(ckpt))
        return checkpoint

    def source_keys(self):
        """Return source tensor names, using the shard index when available."""
        if self.wmap_path is not None:
            keys = set(self.wmap["weight_map"])
            paths = self.extra_model_paths
        else:
            keys = set()
            paths = self.model_paths

        for checkpoint_path in paths:
            checkpoint = self.get_load_ckpt(*os.path.split(checkpoint_path))
            if isinstance(checkpoint, dict):
                keys.update(checkpoint.raw_keys if isinstance(checkpoint, CompressedCheckpoint) else checkpoint.keys())
            else:
                with safetensors.safe_open(checkpoint, framework="pt", device="cpu") as f:
                    keys.update(f.keys())
        return keys

    def checkpoint_for_tensor(self, tensor_name):
        """Return the checkpoint containing *tensor_name*, including companions."""
        if self.wmap_path:
            checkpoint_name = self.wmap["weight_map"].get(tensor_name)
            if tensor_name.rsplit(".", 1)[-1] in (
                "qweight",
                "qzeros",
                "scales",
                "g_idx",
                "weight_global_scale",
                "input_global_scale",
            ):
                prefix = tensor_name.rsplit(".", 1)[0]
                owner = self.wmap["weight_map"].get(prefix + ".weight_packed")
                if owner is None and prefix + ".weight_scale" in self.wmap["weight_map"]:
                    owner = self.wmap["weight_map"].get(prefix + ".weight")
                checkpoint_name = owner or checkpoint_name
            if checkpoint_name:
                return self.get_load_ckpt(self.base_dir, checkpoint_name)
        for checkpoint_path in self.model_paths:
            checkpoint = self.get_load_ckpt(*os.path.split(checkpoint_path))
            if get_weight(checkpoint, tensor_name) is not None:
                return checkpoint
        return None


def get_git_remote_url(model_dir):
    """Gets the git remote URL from a model directory.

    Args:
        model_dir (str): Path to model directory containing .git folder

    Returns:
        str: Repository name in format "owner/repo", or None if not found
    """
    config_path = os.path.join(model_dir, ".git", "config")
    config = configparser.ConfigParser()
    config.read(config_path)
    # Get the URL from the 'remote "origin"' section
    try:
        url = config['remote "origin"']["url"]
        return "/".join(url.split("/")[-2:])
    except KeyError:
        return None


def get_huggingface_model(args):
    """Gets HuggingFace model identifier from directory path or direct model name.

    Args:
        args: Arguments containing model_dir attribute with path to model directory or model identifier

    Returns:
        str: HuggingFace model identifier
    """
    if os.path.exists(args.model_dir):
        huggingface_model = get_git_remote_url(args.model_dir)
        if huggingface_model is None:
            logger.warning("huggingface_model could not be retrieved from model_dir git config")
    else:
        huggingface_model = args.model_dir
    return huggingface_model


def get_weight(checkpoint, tensor_name):
    if isinstance(checkpoint, dict):
        if tensor_name in checkpoint.keys():
            return checkpoint[tensor_name].contiguous()
    else:
        with safetensors.safe_open(checkpoint, framework="pt", device="cpu") as f:
            if tensor_name in f.keys():
                return f.get_tensor(tensor_name).contiguous()
    return None


def compressed_vocabulary_tensors(hf, source, source_transform, params):
    """Find a packed vocabulary head through its aliases, including in single-file checkpoints."""
    if "input_global_scale" not in params:
        return
    prefix = source.removesuffix(".weight")
    checkpoint = hf.checkpoint_for_tensor(prefix + ".qweight")
    if not isinstance(checkpoint, FloatCheckpoint):
        return
    if source_transform is not None:
        raise ValueError("Compressed vocabulary head does not support a source transformation")
    for param in ("qweight", "scales", "weight_global_scale", "input_global_scale"):
        key = prefix + "." + param
        value = get_weight(checkpoint, key)
        if value is not None:
            yield param, key, value, checkpoint.source_keys(key)


def get_shards_map(model_config, hf, nshards):
    """
    Distributes model checkpoints across shards based on layer ranges.

    Args:
        model_config (dict): Configuration dictionary containing model parameters,
            including number of layers.
        hf (object): HuggingfaceFiles dataclass object containing model path and weight mapping.
        nshards (int): Number of shards to distribute the model across.

    Returns:
        tuple: A tuple containing:
            - list of lists: Checkpoint paths for each shard
            - list of ranges: Layer ranges assigned to each shard
    """
    # Compute layer range for each shard
    if "encoder" in model_config.keys():
        n_layers = max(model_config["layers"], model_config["encoder"]["layers"])
    else:
        n_layers = model_config["layers"]
    # Include MTP layers in the shard range computation
    num_mtp = model_config.get("decoder", {}).get("num_mtp_heads", model_config.get("num_mtp_heads", 0)) or 0
    _mtp_start_cfg = KEY_MAPS[hf.arch].get("mtp_layer_start", None) if hasattr(hf, "arch") else None
    mtp_layer_start = n_layers if _mtp_start_cfg is None else _mtp_start_cfg
    n_layers_total = max(n_layers, mtp_layer_start + num_mtp)
    layers_per_shard = math.ceil(n_layers_total / nshards)
    shard_layer_ranges = [
        range(
            layers_per_shard * shard,
            min(layers_per_shard * (shard + 1), n_layers_total),
        )
        for shard in range(nshards)
    ]
    if hf.wmap_path is None:
        # Some exporters (notably AutoRound) put a small set of tensors in
        # model_extra_tensors.safetensors without emitting an index file.
        # Inspect every companion checkpoint for every output shard so layer
        # tensors from that file are not silently skipped.
        return [hf.model_paths] * nshards, shard_layer_ranges

    weightmap = hf.wmap["weight_map"]

    # Initialize a list of checkpoint lists, one for each shard
    shard_checkpoints = [set() for _ in range(nshards)]

    # Check if a layer key belongs to the current shard
    def is_layer_in_range(key, prefix, layer_range, offset=0):
        return (
            prefix
            and key.startswith(prefix)
            and int(key.split(".")[len(prefix.split(".")) - 1]) + offset in layer_range
        )

    decoder_prefix = hf.decoder_layer_prefix
    encoder_prefix = hf.encoder_layer_prefix
    mtp_prefix = hf.mtp_layer_prefix
    mtp_offset = mtp_layer_start if mtp_prefix == "mtp.layers." else 0

    # Loop over the weightmap and distribute checkpoints to the appropriate shards
    for key, ckpt in weightmap.items():
        for shard, layer_range in enumerate(shard_layer_ranges):
            if (
                is_layer_in_range(key, decoder_prefix, layer_range)
                or is_layer_in_range(key, encoder_prefix, layer_range)
                or is_layer_in_range(key, mtp_prefix, layer_range, mtp_offset)
            ):
                shard_checkpoints[shard].add(ckpt)

    # Some exporters omit companion checkpoint files from their weight map.
    # Include them in every output shard; key filtering below selects the
    # tensors assigned to the shard's layer range.
    return [sorted(shards) + hf.extra_model_paths for shards in shard_checkpoints], shard_layer_ranges
