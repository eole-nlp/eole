"""Load a model's weights from a safetensors checkpoint.

This is the only place that knows how a checkpoint is laid out: the shard index,
the quantized layouts (GGUF, bitsandbytes, GPTQ, compressed-float), the
tensor-parallel slicing, and the vocabulary-update path. It used to live inside
:class:`eole.models.model.BaseModel`, which made the model classes look like they
were about checkpoint formats.

:class:`CheckpointLoader` drives the model rather than the other way round: it is
built with the model to fill, reads its ``_checkpoint_key_for_param`` hook to map
names, and hands it back the weights module by module so a large checkpoint is
never resident twice.
"""

import itertools
import os
from glob import glob

import torch
import torch.nn as nn

from eole.inputters.inputter import dict_to_vocabs
from eole.models.model_saver import TP_COL_PARALLEL_LAYERS, TP_ROW_PARALLEL_LAYERS
from eole.utils.logging import logger


def load_safetensors_shards(model_path):
    """Open every shard of a checkpoint and index its keys.

    Returns:
        (list, dict): the opened shards, and a mapping of key to shard index.
    """
    try:
        import safetensors
    except ImportError:
        raise ImportError("run: pip install safetensors, to use safetensors")

    shards = glob(os.path.join(model_path, "model.*.safetensors"))
    if len(shards) == 0:
        raise ValueError("No safetensors file found")
    f = []
    keys_shard = {}
    for i, shard in enumerate(shards):
        f.append(safetensors.safe_open(shard, framework="pt", device="cpu"))
        for key in f[i].keys():
            keys_shard[key] = i
    return f, keys_shard


class CheckpointLoader:
    """Fill a model with the weights of a safetensors checkpoint.

    Args:
        model: the model to load into. Its ``_checkpoint_key_for_param`` maps a
            model parameter name to the name stored in the checkpoint.
        running_config: the training or predict config, for the storage dtype,
            the int8 quantization and the ``update_vocab`` path.
        vocabs: the current source and target vocabularies, needed to place the
            rows of the embeddings when the checkpoint vocabulary differs.
        metadata: the checkpoint metadata, which holds the vocabulary the
            checkpoint was trained with.
    """

    def __init__(self, model, running_config=None, vocabs=None, metadata=None):
        self.model = model
        self.running_config = running_config
        self.vocabs = vocabs
        self.metadata = metadata

    def load(self, model_path, device=torch.device("cpu"), tp_offset=0, strict=False):
        """Load the checkpoint stored under ``model_path``.

        Args:
            model_path: directory holding the ``model.*.safetensors`` shards.
            device: device to move each module to as it is loaded.
            tp_offset: shard index of this rank when the weights are split.
            strict: reject missing required tensors and unexpected checkpoint keys.

        Returns:
            dict: the parameter names that were loaded.
        """
        f, keys_shard = load_safetensors_shards(model_path)
        return self.load_shards(f, keys_shard, device=device, tp_offset=tp_offset, strict=strict)

    def load_shards(self, f, keys_shard, device=torch.device("cpu"), tp_offset=0, strict=False):
        """Load from already-open shards, for checkpoints built in memory.

        Args:
            f: the opened shards, as returned by :func:`load_safetensors_shards`.
            keys_shard: mapping of checkpoint key to the shard that holds it.
            device: device to move each module to as it is loaded.
            tp_offset: shard index of this rank when the weights are split.
            strict: reject missing required tensors and unexpected checkpoint keys.

        Returns:
            dict: the parameter names that were loaded.
        """
        # bitsandbytes quantizes weights when .cuda() is called
        # for huge models we need to save Ram
        # so we load the weights  module by module and transfer them to GPU for quantization
        dtype = getattr(self.running_config, "storage_dtype", torch.float32)
        self.validate_packed_quantization_selection(keys_shard)
        self.model._last_loaded_checkpoint_keys = set(keys_shard)
        if device == torch.device("cpu"):
            tp_offset = 0
        buf_list = [name for name, _ in self.model.named_buffers()]
        updated_params = self._handle_vocab_updates(f, keys_shard)
        keyfound = self._load_parameters_by_module(
            f, keys_shard, updated_params, buf_list, device, dtype, tp_offset, strict
        )
        if not strict:
            self._report_extra_keys(keys_shard, keyfound, buf_list)
        self._reset_lora_to_fp32()
        self._reset_invfreq_to_fp32(buf_list)
        return keyfound

    def validate_packed_quantization_selection(self, keys_shard):
        """Reject replacements that disagree with packed checkpoint weights."""
        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear) and not hasattr(module, "qweight"):
                continue
            packed_key = self.model._checkpoint_key_for_param(f"{name}.qweight")
            weight_key = self.model._checkpoint_key_for_param(f"{name}.weight")
            stored_packed = packed_key in keys_shard
            replaced = hasattr(module, "qweight")
            if stored_packed != replaced and (stored_packed or weight_key in keys_shard):
                raise ValueError(
                    f"Quantization selection for {name} conflicts with checkpoint weights: "
                    f"checkpoint is {'packed' if stored_packed else 'floating-point'}. "
                    "Check quant_layers and quant_exclude_modules."
                )

    def _reset_lora_to_fp32(self):
        """Reset LoRA parameters to FP32 after dtype conversion"""
        for name, param in self.model.named_parameters():
            if "lora" in name:
                module_name, param_name = name.rsplit(".", 1)
                module = self.model.get_submodule(module_name)
                setattr(module, param_name, nn.Parameter(param.to(torch.float32)))

    def _reset_invfreq_to_fp32(self, buf_list):
        """Reset inv_freq rope buffer to FP32 after dtype conversion"""
        for buf in buf_list:
            if "inv_freq" in buf:
                *module_path, buf_name = buf.split(".")
                module = self.model
                for attr in module_path:
                    module = getattr(module, attr)
                old_buf = getattr(module, buf_name)
                new_buf = old_buf.to(dtype=torch.float32)
                module.register_buffer(buf_name, new_buf, persistent=False)

    def _report_extra_keys(self, keys_shard, keyfound, buf_list):
        """Report any extra keys found in checkpoint"""
        for key in keys_shard:
            if key not in keyfound and key not in buf_list:
                logger.warning(f"Extra key in checkpoint: {key}")

    def _get_tp_slices(self, param, base_name, tp_offset, param_name="weight"):
        """
        Returns a tuple of size 2 or 4 depending on param.

        In tensor parallel:
        - Column-parallel layers (TP_COL_PARALLEL_LAYERS) split on output dim (dim 0).
          Their lora_A is replicated (same on all GPUs), so it must NOT be sliced.
        - Row-parallel layers (TP_ROW_PARALLEL_LAYERS) split on input dim (dim 1).
          Their lora_B is replicated (same on all GPUs), so it must NOT be sliced.
        """
        col_start, col_end = 0, param.size(0)
        # lora_A in column-parallel is replicated across GPUs, do not slice
        if base_name in TP_COL_PARALLEL_LAYERS and param_name != "lora_A":
            col_start = param.size(0) * tp_offset
            col_end = param.size(0) * (tp_offset + 1)
        if param.dim() == 2:
            row_start, row_end = 0, param.size(1)
            # lora_B in row-parallel is replicated across GPUs, do not slice
            if base_name in TP_ROW_PARALLEL_LAYERS and param_name != "lora_B":
                row_start = param.size(1) * tp_offset
                row_end = param.size(1) * (tp_offset + 1)
            return col_start, col_end, row_start, row_end
        return col_start, col_end

    def _load_param(self, module_name, module, param_name, param, buf_list, ckpt_t, tp_offset):
        load_checkpoint_tensor = getattr(module, "load_checkpoint_tensor", None)
        if load_checkpoint_tensor is not None:
            load_checkpoint_tensor(param_name, ckpt_t)
            return
        base_name = module_name.split(".")[-1]
        is_buffer = param_name in module._buffers
        is_wq = module.__class__.__name__ == "WQLinear_GEMM"

        # GGUFLinear stores quantized weights as variable-size uint8 buffers
        # whose shape depends on the per-tensor quantization type loaded from
        # the shard.  Skip the size assertion and register the buffer directly.
        if module.__class__.__name__ == "GGUFLinear" and param_name in ("weight", "gguf_qtype"):
            module.register_buffer(param_name, ckpt_t.contiguous())
            if param_name == "gguf_qtype":
                module._sync_qtype_attr()
            return

        if getattr(module, "checkpoint_weight_layout", None) == "compressed_float":
            if is_buffer:
                module.register_buffer(param_name, ckpt_t.contiguous())
            else:
                param.data = ckpt_t.contiguous()
            return

        if getattr(module, "checkpoint_weight_layout", None) == "gptq":
            from eole.modules.quant.quantization_loading import slice_gptq_checkpoint

            sliced = slice_gptq_checkpoint(
                module,
                param_name,
                param,
                ckpt_t,
                tp_offset,
                column_parallel=base_name in TP_COL_PARALLEL_LAYERS,
                row_parallel=base_name in TP_ROW_PARALLEL_LAYERS,
            )
            if sliced is not None:
                if sliced.shape != param.shape:
                    raise ValueError(
                        f"Invalid packed tensor-parallel shard for {module_name}.{param_name}: "
                        f"expected {tuple(param.shape)}, got {tuple(sliced.shape)}"
                    )
                if is_buffer:
                    module.register_buffer(param_name, sliced.contiguous())
                else:
                    param.data = sliced.contiguous()
                return

        # WQLinear_GEMM fix MUST happen before slicing
        if is_wq:
            param.data = param.data.transpose(0, 1)
            ckpt_t = ckpt_t.transpose(0, 1)

        # Scalar buffers such as BatchNorm's num_batches_tracked have no axis to shard.
        if is_buffer and param.dim() == 0:
            if ckpt_t.shape != param.shape:
                raise ValueError(f"Expected a scalar checkpoint buffer for {module_name}.{param_name}")
            module.register_buffer(param_name, ckpt_t)
            return

        slices = self._get_tp_slices(param, base_name, tp_offset, param_name)

        if param.dim() == 2:
            col_start, col_end, row_start, row_end = slices
            sliced = ckpt_t[col_start:col_end, row_start:row_end]
            assert param.size() == sliced.size(), (
                "An error in model's partition and checkpoint's slice was detected, "
                f"[{module_name}, {module}, {param_name}, {param.size()}, {ckpt_t.size()}]"
            )
            if is_buffer:
                if is_wq:
                    module.register_buffer(param_name, sliced.transpose(0, 1).contiguous())
                else:
                    module.register_buffer(param_name, sliced.contiguous())
            else:
                param.data = sliced.contiguous()
        else:
            col_start, col_end = slices
            sliced = ckpt_t[col_start:col_end]
            assert param.size() == sliced.size(), (
                "An error in model's partition and checkpoint's slice was detected, "
                f"[{module_name}, {module}, {param_name}, {param.size()}, {ckpt_t.size()}]"
            )
            if is_buffer:
                module.register_buffer(param_name, sliced.contiguous())
            else:
                param.data = sliced.contiguous()

    def _try_load_parameter(
        self, module_name, module, param_name, param, f, keys_shard, updated_params, buf_list, keyfound, tp_offset
    ):
        """Try to load a parameter from updated_params or keys_shard."""
        # in the case of "adapter.new_line" adapter is not a module hence module_name is ""
        full_name = f"{module_name}.{param_name}" if module_name else f"{param_name}"
        checkpoint_name = self.model._checkpoint_key_for_param(full_name)
        ckpt_t = updated_params.get(full_name)
        loaded_name = full_name
        if ckpt_t is None and checkpoint_name in keys_shard:
            ckpt_t = f[keys_shard[checkpoint_name]].get_tensor(checkpoint_name)
            loaded_name = checkpoint_name
        if ckpt_t is None:
            return False
        self._load_param(module_name, module, param_name, param, buf_list, ckpt_t, tp_offset)
        keyfound[loaded_name] = True
        return True

    def _optional_tensor(self, module, name, has_adapters):
        # Derived caches and deterministic defaults absent from older conversions.
        if name in module._non_persistent_buffers_set:
            return True
        if name in module._buffers and name in ("layer_scalar", "position_ids", "pe"):
            return True
        if name in ("lora_A", "lora_B") and not has_adapters:
            # Fine-tuning a base checkpoint starts with fresh LoRA parameters.
            from eole.modules.mlp.lora import LoRALayer

            return isinstance(module, LoRALayer)
        layout = getattr(module, "checkpoint_weight_layout", None)
        if layout == "gptq" and name == "g_idx":
            return not getattr(module, "desc_act", False)
        if layout == "compressed_float" and name in ("weight_global_scale", "input_global_scale"):
            return module.qweight.dtype == torch.float8_e4m3fn
        return False

    def _load_module_parameters(
        self, module_name, module, f, keys_shard, updated_params, buf_list, keyfound, tp_offset, missing, has_adapters
    ):
        """Load all parameters for a single module"""
        for param_name, param in itertools.chain(
            module.named_buffers(recurse=False), module.named_parameters(recurse=False)
        ):
            loaded = self._try_load_parameter(
                module_name, module, param_name, param, f, keys_shard, updated_params, buf_list, keyfound, tp_offset
            )
            if not loaded and missing is not None and not self._optional_tensor(module, param_name, has_adapters):
                name = f"{module_name}.{param_name}" if module_name else param_name
                missing.add(self.model._checkpoint_key_for_param(name))

    def _load_parameters_by_module(self, f, keys_shard, updated_params, buf_list, device, dtype, tp_offset, strict):
        """Load parameters module by module, moving to device as we go"""
        from eole.modules.moe.expert_placement import ExpertWeightPlacement

        placement = ExpertWeightPlacement(self.model, self.running_config, device)
        keyfound = {}
        missing = set() if strict else None
        has_adapters = any(key.endswith((".lora_A", ".lora_B")) for key in keys_shard)
        # Shared embeddings and tied output heads may be stored under just
        # one of their names. Only accept aliases of the very same parameter.
        if strict:
            aliases = {}
            for name, param in self.model.named_parameters(remove_duplicate=False):
                aliases.setdefault(id(param), []).append(self.model._checkpoint_key_for_param(name))
        # Load leaf modules
        for module_name, module in self.model.named_modules():
            has_children = any(module.children())
            has_own_params = (
                next(module.parameters(recurse=False), None) is not None
                or next(module.buffers(recurse=False), None) is not None
            )
            if not has_children or has_own_params:
                self._load_module_parameters(
                    module_name,
                    module,
                    f,
                    keys_shard,
                    updated_params,
                    buf_list,
                    keyfound,
                    tp_offset,
                    missing,
                    has_adapters,
                )
                module_device = placement.device_for(module_name)
                module_dtype = (
                    None
                    if getattr(module, "preserve_checkpoint_dtype", False)
                    else placement.dtype_for(module_name, dtype)
                )
                if has_children:
                    # Module has both own params and children (e.g. VisionEncoderDecoderModel
                    # with image_newline/view_separator). Move only direct params/buffers to
                    # avoid a recursive .to() that would prematurely pack bitsandbytes 4-bit
                    # weights in child modules before those modules have loaded their weights.
                    for param_name, param in module._parameters.items():
                        if param is not None:
                            param.data = param.data.to(device=module_device, dtype=module_dtype)
                    for buf_name, buf in module._buffers.items():
                        if buf is not None:
                            preserve_dtype = getattr(module, "preserve_checkpoint_dtype", False)
                            buf_dtype = module_dtype if buf.is_floating_point() and not preserve_dtype else buf.dtype
                            module._buffers[buf_name] = buf.to(device=module_device, dtype=buf_dtype)
                else:
                    module.to(device=module_device, dtype=module_dtype)
                if getattr(self.running_config, "compute_dtype", None) == torch.int8:
                    torch.quantization.quantize_dynamic(module, inplace=True)
        if strict:
            for names in aliases.values():
                if len(names) > 1 and any(name in keyfound for name in names):
                    missing.difference_update(names)
            extra = keys_shard.keys() - keyfound.keys()
            errors = []
            if missing:
                errors.append("missing keys: " + ", ".join(sorted(missing)))
            if extra:
                errors.append("extra keys: " + ", ".join(sorted(extra)))
            if errors:
                raise RuntimeError(
                    f"Strict checkpoint load failed for {type(self.model).__name__} (" + "; ".join(errors) + ")"
                )
        return keyfound

    def _handle_vocab_updates(self, f, keys_shard):
        """Handle vocabulary updates when update_vocab flag is set"""
        updated_params = {}
        if not getattr(self.running_config, "update_vocab", False):
            return updated_params
        updated_params["generator.weight"] = self.model.generator.state_dict()["weight"]
        updated_params["generator.bias"] = self.model.generator.state_dict()["bias"]
        # Update embeddings for src and tgt
        emb_names = {"src": "src_emb.embeddings.weight", "tgt": "tgt_emb.embeddings.weight"}
        metadata_vocabs = dict_to_vocabs(self.metadata["vocab"])
        for side, emb_name in emb_names.items():
            if emb_name not in keys_shard:
                continue
            # Initialize embedding tensor
            updated_params[emb_name] = self.model.state_dict()[emb_name]
            new_tokens = []
            checkpoint_emb = f[keys_shard[emb_name]].get_tensor(emb_name)
            # Copy embeddings for existing tokens
            for i, tok in enumerate(self.vocabs[side].ids_to_tokens):
                if tok in metadata_vocabs[side]:
                    old_i = metadata_vocabs[side].lookup_token(tok)
                    updated_params[emb_name][i] = checkpoint_emb[old_i]
                    # Update generator for target side
                    if side == "tgt":
                        generator_weight = f[keys_shard["generator.weight"]].get_tensor("generator.weight")
                        updated_params["generator.weight"][i] = generator_weight[old_i]
                        generator_bias = f[keys_shard["generator.bias"]].get_tensor("generator.bias")
                        updated_params["generator.bias"][i] = generator_bias[old_i]
                else:
                    new_tokens.append(tok)
            logger.info(f"{side}: {len(new_tokens)} new tokens")
        return updated_params
