#!/usr/bin/env python
# Standard Library Imports
import configparser
import ctypes
import json
import logging
import math
import os
import re
import shutil
import struct
from dataclasses import dataclass, field, fields
from typing import Optional

# Third-Party Library Imports
import huggingface_hub
import pyonmttok
import safetensors
import torch
from huggingface_hub import hf_hub_download, utils

# from safetensors.torch import save_file
from sentencepiece import SentencePieceProcessor
from tokenizers import Tokenizer
from tokenizers.processors import TemplateProcessing

# Eole Imports
from eole.bin.convert.compressed_tensors import (
    CompressedCheckpoint,
    PackedCheckpoint,
    FloatCheckpoint,
    ModelOptCheckpoint,
)
from eole.bin import BaseBin
from eole.config import recursive_model_fields_set
from eole.constants import DefaultTokens, TORCH_DTYPES
from eole.inputters.inputter import vocabs_to_dict

# Keep the former import path available for callers of the conversion helper.
from eole.models.hf_config import build_config_dict  # noqa: F401
from eole.models.hf_config import (
    modelopt_fp8_targets,
    validate_config,
    validate_float_config,
    validate_modelopt_config,
)
from eole.models.hf_mappings import KEY_MAPS


def get_sentencepiece_vocab(model_path):
    """Get the vocabulary from a SentencePiece model.

    Args:
        model_path (str): Path to the SentencePiece model file

    Returns:
        list: The vocabulary as a list of strings
    """
    sp_model = SentencePieceProcessor(model_file=model_path)
    n_words = sp_model.vocab_size()
    return [sp_model.id_to_piece(i) for i in range(n_words)]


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

        if os.path.exists(args.model_dir):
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

        if include_dspark:
            with open(paths["config_path"], encoding="utf-8") as stream:
                config = json.load(stream)
            if config.get("model_type") == "inkling2_loop" and config.get("mtp_config"):
                paths["dspark_path"] = get_file_fn("mtp.safetensors", required=False)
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

        return cls(**paths, model_dir=args.model_dir, token=args.token)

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

    @property
    def encoder_layer_prefix(self):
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
        if os.path.exists(os.path.join(dir_path, file_path)):
            ckpt_path = os.path.join(dir_path, file_path)
        else:
            try:
                ckpt_path = huggingface_hub.hf_hub_download(
                    repo_id=self.model_dir,
                    filename=file_path,
                    token=self.token,
                )
            except huggingface_hub.utils.EntryNotFoundError:
                raise huggingface_hub.utils.EntryNotFoundError("Checkpoint not found on the hub")
            except PermissionError:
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
            logging.warning("huggingface_model could not be retrieved from model_dir git config")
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


def check_tokenizer_config(hf):
    config = hf.config
    add_bos_token = hf.tokenizer_config.get("add_bos_token", hf.tokenizer_config.get("bos_token", None) is not None)
    # Prefer the inline template from tokenizer_config.json; fall back to a
    # standalone chat_template.jinja file (used by some modern HF models).
    chat_template_value = hf.tokenizer_config.get("chat_template", None)
    if chat_template_value is None and hf.chat_template_jinja_path is not None:
        chat_template_value = hf.chat_template_jinja
    chat_template = {"chat_template": chat_template_value}
    eos_token_id = config.get("eos_token_id", None)
    optional_eos = []
    if isinstance(eos_token_id, list) and "added_tokens_decoder" in hf.tokenizer_config:
        eos_tokens = [hf.tokenizer_config["added_tokens_decoder"][str(index)]["content"] for index in eos_token_id]
        optional_eos = eos_tokens[1:]
    # Automatically convert added_tokens into mapped_tokens
    mapped_tokens = [
        (
            token["content"],
            re.sub(r"<\|([^|]*)\|>", "\uff5f\\1\uff60", token["content"]),
        )
        for token in hf.tokenizer_config.get("added_tokens_decoder", {}).values()
    ]
    return (add_bos_token, chat_template, optional_eos, mapped_tokens)


def check_special_tokens(hf):
    vocabs = {"specials": {}}
    if hf.special_tokens is not None:
        special_tokens_map = hf.special_tokens
        for token_name in ["bos_token", "unk_token", "eos_token", "pad_token"]:
            token = special_tokens_map.get(token_name, None)
            if isinstance(token, list):
                vocabs["specials"][token_name] = token[0]
            elif isinstance(token, str):
                vocabs["specials"][token_name] = token
            elif isinstance(token, dict):
                vocabs["specials"][token_name] = token["content"]
    elif hf.tokenizer_config is not None:
        for token_name in ["bos_token", "unk_token", "eos_token", "pad_token"]:
            token = hf.tokenizer_config.get(token_name, None)
            if isinstance(token, list):
                vocabs["specials"][token_name] = token[0]
            elif isinstance(token, str):
                vocabs["specials"][token_name] = token
            elif isinstance(token, dict):
                vocabs["specials"][token_name] = token["content"]
    return vocabs


def check_generation_config(hf):
    if hf.generation_config is None:
        return {}
    generation_config_dict = {}
    # we probably need a better mapping at some point
    keys = ["top_k", "top_p", "temperature", "max_length"]
    generation_config_dict = {key: hf.generation_config[key] for key in keys if key in hf.generation_config}
    return generation_config_dict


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


class _StreamingTensorStore:
    """Write safetensors tensors to disk immediately to avoid RAM accumulation.

    Acts as a write-only dict-like store. Each tensor assigned via __setitem__
    is serialised to a temporary data file instantly, so peak RAM stays bounded
    by one layer's worth of tensors rather than the entire output shard.
    Call .save(path) to flush and assemble the final safetensors file.
    """

    # safetensors dtype string for each torch dtype we may encounter
    _DTYPE_MAP = {
        torch.float64: "F64",
        torch.float32: "F32",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.int64: "I64",
        torch.int32: "I32",
        torch.int16: "I16",
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.float8_e4m3fn: "F8_E4M3",
    }

    def __init__(self, tmp_path: str):
        self._tmp_path = tmp_path
        self._fp = open(tmp_path, "wb")
        self._meta: dict = {}
        self._offset: int = 0

    def __setitem__(self, name: str, tensor):
        t = tensor.contiguous()
        dtype_str = self._DTYPE_MAP[t.dtype]
        nbytes = t.nbytes
        self._meta[name] = {
            "dtype": dtype_str,
            "shape": list(t.shape),
            "data_offsets": [self._offset, self._offset + nbytes],
        }
        self._write_tensor_bytes(t, nbytes)
        self._offset += nbytes

    _CHUNK_SIZE = 1 << 30  # 1 GiB — safely under INT32_MAX

    def _write_tensor_bytes(self, t, nbytes: int):
        ptr = t.data_ptr()
        written = 0
        while written < nbytes:
            chunk = min(self._CHUNK_SIZE, nbytes - written)
            self._fp.write(ctypes.string_at(ptr + written, chunk))
            written += chunk

    def keys(self):
        return self._meta.keys()

    def save(self, output_path: str) -> None:
        """Finalize: assemble header + raw data into a valid safetensors file."""
        self._fp.flush()
        self._fp.close()
        self._fp = None

        # safetensors requires a "__metadata__" key in the header.
        header = {"__metadata__": {}}
        header.update(self._meta)
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        # Safetensors spec: header must be padded to a multiple of 8 bytes with spaces.
        pad = (-len(header_bytes)) % 8
        header_bytes += b" " * pad

        with open(output_path, "wb") as fout:
            fout.write(struct.pack("<Q", len(header_bytes)))
            fout.write(header_bytes)
            with open(self._tmp_path, "rb") as ftmp:
                shutil.copyfileobj(ftmp, fout, length=64 * 1024 * 1024)

        os.remove(self._tmp_path)


def check_conversion_completeness(all_src_keys, consumed_src_keys):
    """Check that every source checkpoint tensor was accounted for during conversion.

    Tensors that exist in the source checkpoints but were never read and stored
    in any output shard are printed as warnings.

    Args:
        all_src_keys (set): All tensor keys from the source checkpoint(s).
        consumed_src_keys (set): Source keys that contributed to at least one
            output tensor.

    Returns:
        set: Source keys that were not converted (empty when everything matched).
    """
    unconverted = all_src_keys - consumed_src_keys
    if unconverted:
        print("\nWARNING: %d source tensor(s) were not converted:" % len(unconverted))
        for key in sorted(unconverted):
            print("  - %s" % key)
    else:
        print("\nAll source tensors were successfully converted.")
    return unconverted


def check_conversion_equality(hf, conversion_details, target_dtype):
    """Verify that every converted tensor in the output matches its source.

    For each entry in *conversion_details* the corresponding source tensor is
    reloaded from disk, the same transformation that was applied during
    conversion is re-applied, and the result is compared element-wise with the
    tensor that was written to the output shard.  Any mismatch is reported.

    Args:
        hf (HuggingfaceFiles): Source model files dataclass (used to reload
            source tensors).
        conversion_details (list[dict]): One dict per written output tensor,
            each containing:
            - ``shard_path``  – path of the output safetensors shard file
            - ``eole_key``    – tensor key inside that shard
            - ``srckey``      – full tensor key in the source checkpoint
            - ``srcmap``      – optional eval-string transformation (or None)
            - ``context``     – variable bindings for the eval string
            - ``special``     – optional post-transform tag (e.g. "unsqueeze(0)")
        target_dtype: Target torch dtype applied during conversion, or None.

    Returns:
        list[tuple]: ``(eole_key, reason)`` pairs for every mismatch found.
            Empty when all tensors matched.
    """
    mismatches = []
    output_readers = {}
    print("\nVerifying converted tensor equality (%d tensors)..." % len(conversion_details))
    for detail in conversion_details:
        shard_path = detail["shard_path"]
        eole_key = detail["eole_key"]
        srckey = detail["srckey"]
        srcmap = detail["srcmap"]
        context = detail["context"]
        special = detail["special"]

        # Reload the source tensor from the appropriate checkpoint file.
        ckpt = hf.checkpoint_for_tensor(srckey)

        src = get_weight(ckpt, srckey) if ckpt is not None else None
        if src is None:
            mismatches.append((eole_key, "source tensor '%s' could not be loaded" % srckey))
            continue

        # Re-apply the same transformation used during conversion.
        if srcmap is not None:
            src = eval("w" + srcmap, {"w": src, **context}).contiguous()

        # Re-apply any special post-transform.
        if special == "unsqueeze(0)":
            src = src.unsqueeze(0)

        # Cast to the same dtype that was applied during conversion.
        compressed_float = isinstance(ckpt, FloatCheckpoint) and srckey.endswith(
            (".qweight", ".scales", ".weight_global_scale", ".input_global_scale")
        )
        if (
            target_dtype is not None
            and src.is_floating_point()
            and not (compressed_float or detail.get("preserve_dtype"))
        ):
            src = src.to(target_dtype)

        # Load the corresponding tensor from the saved output shard.
        if shard_path not in output_readers:
            reader = safetensors.safe_open(shard_path, framework="pt", device="cpu")
            output_readers[shard_path] = reader, set(reader.keys())
        reader, output_keys = output_readers[shard_path]
        if eole_key not in output_keys:
            mismatches.append((eole_key, "key not found in output shard '%s'" % shard_path))
            continue
        tgt = reader.get_tensor(eole_key)

        # Element-wise comparison.
        equal = (
            src.dtype == tgt.dtype
            and src.shape == tgt.shape
            and torch.equal(src.reshape(-1).view(torch.uint8), tgt.reshape(-1).view(torch.uint8))
            if src.dtype == torch.float8_e4m3fn
            else torch.equal(src, tgt)
        )
        if not equal:
            mismatches.append((eole_key, "values differ between source (after transform) and output"))

    if mismatches:
        print("\nERROR: %d converted tensor(s) do not match their source:" % len(mismatches))
        for key, reason in mismatches:
            print("  - %s: %s" % (key, reason))
    else:
        print("All %d converted tensors match their source." % len(conversion_details))
    return mismatches


@dataclass(frozen=True)
class _LayerPosition:
    """Where an eole layer sits in the output, and where its source tensors start."""

    section: str
    index: int
    layer_offset: int
    source_layer_offset: int
    hf_prefix: str
    eole_prefix: str


@dataclass
class _LayerTensor:
    """One eole tensor read from a source layer, ready to be written to a shard."""

    eole_key: str
    tensor: torch.Tensor
    source_key: str
    source_map: Optional[str]
    context: dict
    preserve_dtype: bool
    source_keys: set


class _ShardWriter:
    """Write the tensors of one output shard and record how each one was produced."""

    def __init__(self, model_config, output_path, params, target_dtype, preserve_dtype_weights, consumed, details):
        self.model_config = model_config
        self.output_path = output_path
        self.params = params
        self.target_dtype = target_dtype
        self.preserve_dtype_weights = preserve_dtype_weights
        self.consumed = consumed
        self.details = details
        self.store = _StreamingTensorStore(output_path + ".part")

    def has(self, eole_key):
        """Tell whether this shard already holds ``eole_key``."""
        return eole_key in self.store.keys()

    def add(self, eole_key, tensor, source_key, source_map, context, special=None, preserve_dtype=None):
        """Write one tensor, keeping the first source that produced a given key."""
        if self.has(eole_key):
            return False
        self.store[eole_key] = tensor
        detail = {
            "shard_path": self.output_path,
            "eole_key": eole_key,
            "srckey": source_key,
            "srcmap": source_map,
            "context": context,
            "special": special,
        }
        if preserve_dtype is not None:
            detail["preserve_dtype"] = preserve_dtype
        self.details.append(detail)
        return True

    def cast(self, tensor, preserve_dtype):
        """Cast a floating tensor to the requested dtype unless it must stay as-is."""
        if self.target_dtype is not None and tensor.is_floating_point() and not preserve_dtype:
            return tensor.to(self.target_dtype)
        return tensor

    def save(self, shard):
        print("Saving output model shard: %d" % shard)
        self.store.save(self.output_path)


def _checkpoint_keys(checkpoint):
    """List the tensor names held by one source checkpoint file."""
    if isinstance(checkpoint, dict):
        return set(checkpoint.keys())
    with safetensors.safe_open(checkpoint, framework="pt", device="cpu") as handle:
        return set(handle.keys())


def _shard_key_maps(model_config, mappings):
    """Build the decoder key map and the set of tensors whose dtype must be preserved."""
    decoder_mapping = {}
    preserve_dtype_weights = set(mappings.get("decoder_preserve_dtype", ()))
    for target, source in mappings.get("decoder", {}).items():
        if target.startswith(".mlp.experts."):
            expert = target.split(".")[3]
            if expert.isdigit() and int(expert) >= model_config.get("num_experts", 0):
                continue
        decoder_mapping[target] = source
    for target, (source, config_name) in mappings.get("decoder_sharded_weights", {}).items():
        count = model_config["decoder"][config_name]["shards"]
        for index in range(count):
            target_key = f"{target}{index}."
            decoder_mapping[target_key] = f"{source}{index}."
            preserve_dtype_weights.add(target_key)
    return decoder_mapping, preserve_dtype_weights


def _mtp_first_layer(hf, model_config):
    """Source index of the first MTP head, which follows the decoder and encoder layers."""
    mtp_start = KEY_MAPS[hf.arch].get("mtp_layer_start", None)
    if mtp_start is not None:
        return mtp_start
    if "encoder" in model_config:
        return max(model_config["layers"], model_config.get("encoder", {}).get("layers", 0))
    return model_config["layers"]


def _layer_prefix_mapping(hf, mtp_first_layer):
    """Sources and destinations of the four sections a checkpoint can stack."""
    return (
        ("encoder", hf.encoder_layer_prefix, "encoder.transformer_layers.", 0, 0),
        ("encoder.sam", hf.encoder_sam_layer_prefix, "encoder.sam.blocks.", 0, 0),
        ("decoder", hf.decoder_layer_prefix, "decoder.transformer_layers.", 0, 0),
        (
            "mtp",
            hf.mtp_layer_prefix,
            "mtp_heads.",
            mtp_first_layer,
            mtp_first_layer if hf.mtp_layer_prefix == "mtp.layers." else 0,
        ),
    )


def _section_takes_layer(model_config, section, layer_index, layer_offset):
    """Tell whether a source layer index belongs to the section being mapped."""
    if section == "mtp":
        num_mtp = model_config.get("decoder", {}).get("num_mtp_heads", model_config.get("num_mtp_heads", 0)) or 0
        return layer_offset <= layer_index < layer_offset + num_mtp
    if section == "decoder":
        return layer_index < model_config["layers"]
    return True


def _source_context(model_config, section):
    """Values a source transformation may reference by name."""
    hidden_size = (
        model_config["hidden_size"]
        if section.startswith("decoder") or section == "mtp"
        else model_config["encoder"]["hidden_size"]
    )
    return {
        "hidden_size": hidden_size,
        "transformer_ff": model_config["transformer_ff"],
        "moe_transformer_ff": model_config.get("decoder", {}).get(
            "moe_transformer_ff",
            model_config.get("moe_transformer_ff", 0),
        ),
    }


def _read_layer_tensor(writer, position, target, source, param, checkpoint, ckpt_keys, cache):
    """Read and rename one eole tensor of one source layer, or None when it is absent."""
    srckey, srcmap = source if isinstance(source, tuple) else (source, None)
    if srckey.endswith("."):
        srckey = srckey + param
    full_srckey = position.hf_prefix + str(position.index - position.source_layer_offset) + srckey

    # Cache raw tensors read from this checkpoint+layer to avoid re-reading the
    # same stacked tensor (e.g. mlp.experts.gate_up_proj) hundreds of times when
    # splitting MoE expert weights.
    if full_srckey not in cache:
        if full_srckey not in ckpt_keys:
            cache[full_srckey] = None
        elif srcmap is not None:
            cache[full_srckey] = get_weight(checkpoint, full_srckey)
    if full_srckey in cache:
        w = cache[full_srckey]
    else:
        w = get_weight(checkpoint, full_srckey)
    if w is None:
        return None

    source_keys = checkpoint.source_keys(full_srckey) if isinstance(checkpoint, CompressedCheckpoint) else {full_srckey}
    if srcmap is not None:
        context = _source_context(writer.model_config, position.section)
        w = eval("w" + srcmap, {"w": w, **context}).contiguous()
    else:
        context = {}
    compressed_float = isinstance(checkpoint, FloatCheckpoint) and param in (
        "qweight",
        "scales",
        "weight_global_scale",
        "input_global_scale",
    )
    preserve_dtype = compressed_float or target in writer.preserve_dtype_weights
    w = writer.cast(w, preserve_dtype)
    target_key = target + param if target.endswith(".") else target
    return _LayerTensor(
        eole_key=position.eole_prefix + str(position.index - position.layer_offset) + target_key,
        tensor=w,
        source_key=full_srckey,
        source_map=srcmap,
        context=context,
        preserve_dtype=preserve_dtype,
        source_keys=source_keys,
    )


def _iter_layer_tensors(writer, position, key_map, checkpoint, ckpt_keys, cache):
    """Yield the eole tensors of one source layer in mapping order, one at a time."""
    for target, source in key_map.items():
        # Some mapping entries only describe a module prefix, not a convertible tensor.
        if not isinstance(source, (str, tuple)):
            continue
        for param in writer.params:
            tensor = _read_layer_tensor(writer, position, target, source, param, checkpoint, ckpt_keys, cache)
            if tensor is not None:
                yield tensor


def _write_gemma4_value_from_key(writer, hf, position, tensor):
    """Tie linear_values to linear_keys where Gemma4 stores no v_proj (k_equal_v)."""
    if ".self_attn.linear_keys." not in tensor.eole_key:
        return
    if position.section != "decoder" or hf.arch not in ("Gemma4ForCausalLM", "Gemma4ForConditionalGeneration"):
        return
    if not hf.config.get("text_config", hf.config).get("attention_k_eq_v", False):
        return
    layer_types = writer.model_config.get("decoder", {}).get("layer_types", [])
    if position.index >= len(layer_types) or layer_types[position.index] != "full_attention":
        return
    writer.add(
        tensor.eole_key.replace(".self_attn.linear_keys.", ".self_attn.linear_values."),
        tensor.tensor,
        tensor.source_key,
        tensor.source_map,
        tensor.context,
        special="gemma4_kv_eq",
    )


def _write_layer_tensors(writer, hf, position, key_map, checkpoint, ckpt_keys, cache):
    """Write every eole tensor of one source layer for one section."""
    for tensor in _iter_layer_tensors(writer, position, key_map, checkpoint, ckpt_keys, cache):
        writer.consumed.update(tensor.source_keys)
        if not writer.add(
            tensor.eole_key,
            tensor.tensor,
            tensor.source_key,
            tensor.source_map,
            tensor.context,
            preserve_dtype=tensor.preserve_dtype,
        ):
            continue
        _write_gemma4_value_from_key(writer, hf, position, tensor)


def _write_packed_generator(writer, hf, srckey, srcmap):
    """Write the parts of a compressed vocabulary head, and tell whether one was written."""
    for param, source_key, value, source_keys in compressed_vocabulary_tensors(hf, srckey, srcmap, writer.params):
        writer.consumed.update(source_keys)
        writer.add("generator." + param, value, source_key, None, {})
    return writer.has("generator.qweight")


def _write_model_level_tensor(writer, hf, target, srckey, srcmap):
    """Write one tensor that lives outside the transformer layers."""
    checkpoint = hf.checkpoint_for_tensor(srckey)
    if checkpoint is None:
        return
    w = get_weight(checkpoint, srckey)
    if w is None:
        return
    writer.consumed.add(srckey)
    context = {
        "hidden_size": writer.model_config["hidden_size"],
        "transformer_ff": writer.model_config["transformer_ff"],
    }
    if srcmap is not None:
        w = eval("w" + srcmap, {"w": w, **context}).contiguous()
    w = writer.cast(w, preserve_dtype=False)
    special = None
    if target == "encoder.class_embedding.weight":
        w = w.unsqueeze(0)
        special = "unsqueeze(0)"
    writer.add(target, w, srckey, srcmap, context, special=special)


def _write_model_level_tensors(writer, hf):
    """Write the embeddings, the output projection and the model-level norms on shard 0.

    Gemma4MultimodalEmbedder uses Gemma4RMSNorm(with_scale=False), which has no
    learnable weight, so there is no adapter.norm.weight to inject here: Eole's
    Gemma4MultiModalProjector uses RMSNormNoScale. A zeros tensor used to be
    written and then reported as an extra key when loading the checkpoint.
    """
    for target in KEY_MAPS[hf.arch].keys():
        if writer.model_config["share_decoder_embeddings"] and target == "generator.weight":
            continue
        source = KEY_MAPS[hf.arch][target]
        srckey, srcmap = source if isinstance(source, tuple) else (source, None)
        if not isinstance(srckey, str):
            continue
        if target == "generator.weight" and _write_packed_generator(writer, hf, srckey, srcmap):
            continue
        _write_model_level_tensor(writer, hf, target, srckey, srcmap)


def build_shards(model_config, hf, args, params):
    """
    Build sharded model files from HuggingFace checkpoint.

    Args:
        model_config (dict): Configuration dictionary containing model architecture settings
        hf (HuggingfaceFiles): dataclass containing model files and configuration
        args (Namespace): Command line arguments containing nshards and output path
        params (list): List of parameter names to convert

    The function splits the model into shards and saves them as safetensor files.
    Layer parameters are distributed across shards based on the sharding configuration.
    The first shard contains embeddings and model-level parameters on top of its layer split.
    """
    shard_checkpoints, shard_layer_ranges = get_shards_map(model_config, hf, args.nshards)
    target_dtype = TORCH_DTYPES[args.dtype] if args.dtype is not None else None

    if target_dtype is not None and model_config.get("decoder", {}).get("layer_loop"):
        raise ValueError("Looped decoder conversion requires the original checkpoint dtypes; omit --dtype")

    # Collect every tensor key present in the source checkpoint(s) upfront.
    all_src_keys = hf.source_keys()
    consumed_src_keys = set()
    conversion_details = []
    mappings = KEY_MAPS[hf.arch]
    decoder_mapping, preserve_dtype_weights = _shard_key_maps(model_config, mappings)
    prefix_mapping = _layer_prefix_mapping(hf, _mtp_first_layer(hf, model_config))

    for shard in range(args.nshards):
        print("starting output shard: %d/%d" % (shard + 1, args.nshards))
        output_path = os.path.join(args.output, "model.{:02d}.safetensors".format(shard))
        writer = _ShardWriter(
            model_config,
            output_path,
            params,
            target_dtype,
            preserve_dtype_weights,
            consumed_src_keys,
            conversion_details,
        )

        if shard == 0:
            _write_model_level_tensors(writer, hf)

        # TODO: could we reverse the mapping and loop on params instead? (would reduce conditions)
        for ckpt in shard_checkpoints[shard]:
            print("Loading %s" % ckpt)
            checkpoint = hf.checkpoint(ckpt)
            ckpt_keys = _checkpoint_keys(checkpoint)
            for layer_index in shard_layer_ranges[shard]:
                cache = {}
                for section, hf_prefix, eole_prefix, layer_offset, source_layer_offset in prefix_mapping:
                    if hf_prefix is None:
                        continue
                    if not _section_takes_layer(model_config, section, layer_index, layer_offset):
                        continue
                    key_map = decoder_mapping if section == "decoder" else mappings.get(section, {})
                    position = _LayerPosition(
                        section,
                        layer_index,
                        layer_offset,
                        source_layer_offset,
                        hf_prefix,
                        eole_prefix,
                    )
                    _write_layer_tensors(writer, hf, position, key_map, checkpoint, ckpt_keys, cache)

        writer.save(shard)

    return all_src_keys, consumed_src_keys, conversion_details


def check_sentencepiece_tokenizer(hf):
    tokenizer_basename = os.path.basename(hf.tokenizer_model)
    if hf.tokenizer_json is not None:
        tokenizer_vocab = hf.tokenizer["model"]["vocab"]
        if isinstance(tokenizer_vocab, dict):
            vocab = list(hf.tokenizer["model"]["vocab"].keys())
        elif isinstance(tokenizer_vocab, list):
            vocab = [token for token, freq in tokenizer_vocab]
        else:
            raise NotImplementedError(f"Type {type(tokenizer_vocab)} is not supported for SentencePiece vocab.")
    else:
        vocab = get_sentencepiece_vocab(hf.tokenizer_model)
        if hf.tokenizer_json is not None:
            # We need to add 'added_tokens' that are not in the SP model
            newtokens = [tok["content"] for tok in hf.tokenizer["added_tokens"] if tok["content"] not in vocab]
            vocab.extend(newtokens)
            for tok in hf.tokenizer["added_tokens"]:
                vocab[tok["id"]] = tok["content"]
    src_vocab = pyonmttok.build_vocab_from_tokens(
        vocab,
    )
    return src_vocab, tokenizer_basename


def check_bpe_tokenizer(hf, vocabs, directory_path):
    config = hf.config.get("text_config", hf.config)
    vocab_size = hf.vocab_size
    # gpt2_pretok
    pre_tokenizer = hf.tokenizer.get("pre_tokenizer", None) or {}
    pretokenizers = pre_tokenizer.get("pretokenizers", None)
    if pretokenizers is None:
        pretokenizers = [pre_tokenizer]
    gpt2_pretok = False
    for pretokenizer in pretokenizers:
        if pretokenizer.get("type", None) == "ByteLevel":
            gpt2_pretok = True
    if "pad_token" in vocabs["specials"]:
        vocab = [tok for tok in hf.tokenizer["model"]["vocab"]]
    else:
        vocab = [
            tok if tok != "Ā" else DefaultTokens.PAD
            # "Ā" is '\x00' in unicode (cf tokenize.py gpt2 mapping)
            for tok in hf.tokenizer["model"]["vocab"]
        ]
        if DefaultTokens.PAD in vocab:
            vocabs["specials"]["pad_token"] = DefaultTokens.PAD
    voc_size = len(vocab)
    if vocab_size > voc_size:
        for i in range(vocab_size - voc_size):
            vocab.append(DefaultTokens.VOCAB_PAD + str(i))
    for tok in hf.tokenizer["added_tokens"]:
        vocab[tok["id"]] = tok["content"]
    src_vocab = pyonmttok.build_vocab_from_tokens(vocab)
    # TODO: not sure for which model(s) this is needed
    for token_name in ["bos_token", "unk_token", "eos_token", "pad_token"]:
        if f"{token_name}_id" in config.keys():
            token = config[f"{token_name}_id"]
            if isinstance(token, list):
                vocabs["specials"][token_name] = vocab[token[0]]
            elif isinstance(token, str):
                vocabs["specials"][token_name] = vocab[token]
            # elif isinstance(token, dict):
            #     vocabs["specials"][token_name] = token["content"]
    tokenizer_basename = "bpe.model"
    with open(os.path.join(directory_path, tokenizer_basename), "w", encoding="utf-8") as bpemodel:
        bpemodel.write("v3;false;false;false;Ġ;Ġ\n")
        for merge in hf.tokenizer["model"]["merges"]:
            if isinstance(merge, str):
                bpemodel.write(merge + "\n")
            elif isinstance(merge, list):
                bpemodel.write(" ".join(merge) + "\n")
            else:
                raise NotImplementedError(f"Type {type(merge)} is not supported for BPE merges.")
    return src_vocab, tokenizer_basename, vocabs, gpt2_pretok


def save_vocab(vocabs, src_vocab, directory_path):
    vocabs["src"] = src_vocab
    vocabs["tgt"] = src_vocab
    vocab_dict = vocabs_to_dict(vocabs)
    with open(os.path.join(directory_path, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab_dict, f, indent=2, ensure_ascii=False)

    with open(os.path.join(directory_path, "vocab.txt"), "w", encoding="utf-8") as vocabfile:
        for tok in vocab_dict["src"]:
            vocabfile.write(tok.replace("\n", DefaultTokens.SEP) + "\n")


class LlamaHFConverter(BaseBin):
    @classmethod
    def add_args(cls, parser):
        parser.add_argument(
            "--model_dir",
            type=str,
            required=True,
            help="""Path to the input (to convert) model directory""",
        )

        parser.add_argument(
            "--output",
            type=str,
            required=True,
            help="""Path to the output (converted) model directory""",
        )
        parser.add_argument(
            "--nshards",
            type=int,
            default=1,
            help="""Number of safetensors shards weights will be spread across.""",
        )
        parser.add_argument(
            "--token",
            type=str,
            default=None,
            help="""HF token""",
        )
        parser.add_argument(
            "--dtype",
            type=str,
            default=None,
            choices=TORCH_DTYPES.keys(),
            help="Specify which dtype to save model parameters into, " "default will keep the same as the input.",
        )
        parser.add_argument(
            "--tokenizer",
            type=str,
            default="hf",
            choices=["hf", "onmt"],
            help="Specify which tokenizer should be used by default.",
        )
        parser.add_argument(
            "--check-tensors",
            action="store_true",
            default=False,
            help=(
                "After conversion, verify completeness (every source tensor "
                "was consumed) and equality (every output tensor matches its "
                "source after the same transform)."
            ),
        )
        parser.add_argument(
            "--config-only",
            action="store_true",
            default=False,
            help=("Skip weight conversion entirely and only write config.json " "to the output directory."),
        )

    @classmethod
    def run(cls, args):
        from eole.models.hf_loader import build_train_config

        hf = HuggingfaceFiles.fetch(args, include_dspark=not args.config_only)

        # Build eole config and vocab using the shared helper
        train_config, vocabs, params, model_config, inference_dict = build_train_config(
            hf,
            args.output,
            tokenizer_pref=args.tokenizer,
            dtype=args.dtype,
            use_env_path=True,
        )

        # Strip tokenizer post_processor for Whisper models.
        # This must happen after build_train_config() (which writes the BPE/tokenizer
        # artifacts) so we can save a cleaned version over the original.
        if hf.arch == "WhisperForConditionalGeneration" and hf.tokenizer_json:
            tokenizer = Tokenizer.from_file(hf.tokenizer_json)
            tokenizer.post_processor = TemplateProcessing(
                single="$A",
                pair="$A $B",
                special_tokens=[],
            )
            clean_tokenizer_path = os.path.join(args.output, "tokenizer.json")
            tokenizer.save(clean_tokenizer_path)
            print("Stripped tokenizer post_processor for Whisper model")

        # Save vocab files to output model directory
        save_vocab(vocabs, vocabs["src"], args.output)

        # Build shards (skipped when --config-only is set)
        if not args.config_only:
            all_src_keys, consumed_src_keys, conversion_details = build_shards(model_config, hf, args, params)
            unconverted = all_src_keys - consumed_src_keys
            for prefix, component in KEY_MAPS[hf.arch].get("unsupported_weight_prefixes", {}).items():
                skipped = {key for key in unconverted if key.startswith(prefix)}
                if skipped:
                    print(f"Skipped {len(skipped)} tensor(s) for the unsupported {component} ({prefix}*)")
                    all_src_keys.difference_update(skipped)

            # Post-conversion validation (opt-in via --check-tensors)
            if args.check_tensors:
                target_dtype = TORCH_DTYPES[args.dtype] if args.dtype is not None else None
                check_conversion_completeness(all_src_keys, consumed_src_keys)
                check_conversion_equality(hf, conversion_details, target_dtype)

        # Grab only explicitly set fields to save in the model's json config
        config_dict = recursive_model_fields_set(train_config)

        # Whisper-specific: update the tokenizer path in the serialised config to
        # point at the cleaned tokenizer.json (post_processor stripped above).
        if hf.arch == "WhisperForConditionalGeneration" and hf.tokenizer_json:
            (
                config_dict.setdefault("transforms_configs", {})
                .setdefault("huggingface_tokenize", {})
                .__setitem__("path", clean_tokenizer_path)
            )

        # Add inference related settings for transparent default behaviour
        config_dict["inference"] = inference_dict

        with open(os.path.join(args.output, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)

        if hf.dspark_path is not None:
            destination = os.path.join(args.output, "mtp.safetensors")
            if os.path.realpath(hf.dspark_path) != os.path.realpath(destination):
                shutil.copy2(hf.dspark_path, destination)

        # Copy chat_template.jinja to the output directory so the converted
        # model is self-contained (needed when the source is a local directory,
        # since hub downloads already land in args.output).
        if hf.chat_template_jinja_path is not None:
            dest = os.path.join(args.output, "chat_template.jinja")
            if os.path.normpath(hf.chat_template_jinja_path) != os.path.normpath(dest):
                shutil.copy2(hf.chat_template_jinja_path, dest)
