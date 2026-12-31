import errno
import os
import torch
import json
import shutil
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from eole.utils.logging import logger
from eole.data.vocab_io import save_vocab, vocabs_to_dict
from eole.modules.mlp.lora import lora_state_dict
from eole.config import recursive_model_fields_set
from eole.config.run import TrainConfig
from eole.constants import DefaultTokens

try:
    from safetensors.torch import save_file
except ImportError:
    raise ImportError("run: pip install safetensors, to use safetensors")

# Tensor-parallel layer name groups.
# Column-parallel layers split the *output* dimension (dim 0) across GPUs.
# Their lora_A weight is replicated (input dim is not split).
TP_COL_PARALLEL_LAYERS = frozenset({"linear_keys", "linear_values", "linear_query", "gate_up_proj", "up_proj"})
# Row-parallel layers split the *input* dimension (dim 1) across GPUs.
# Their lora_B weight is replicated (output dim is not split).
TP_ROW_PARALLEL_LAYERS = frozenset({"final_linear", "down_proj"})


def build_model_saver(config, model, vocabs, optim, device_id, transforms):

    model_saver = TrainingModelSaver(
        # config.training.save_model,
        config.training.model_path,
        model,
        config,
        vocabs,
        optim,
        config.training.keep_checkpoint,
        config.training.save_format,
        device_id,
        transforms,
    )
    return model_saver


def get_metadata(model_path):
    """
    Load metadata from `model_path` if any else return `None`.
    """
    metadata = None
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"{model_path} does not seem to exist.")
    elif os.path.isdir(model_path):
        os.environ["MODEL_PATH"] = model_path
        logger.info("Loading metadata from %s" % model_path)
        metadata = {}
        config_path = os.path.join(model_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                config_dict = json.loads(os.path.expandvars(f.read()))
                # drop data to prevent validation issues
                config_dict["data"] = {}
                _config = TrainConfig(**config_dict)
                metadata["config"] = _config
        else:
            raise FileNotFoundError(f"{model_path} does not contain config.json")
        vocab_path = os.path.join(model_path, "vocab.json")
        if os.path.exists(vocab_path):
            with open(vocab_path, encoding="utf-8") as f:
                metadata["vocab"] = json.load(f)
            # use default specials if not specified
            if "specials" not in metadata["vocab"].keys():
                metadata["vocab"]["specials"] = {
                    "bos_token": DefaultTokens.BOS,
                    "pad_token": DefaultTokens.PAD,
                    "eos_token": DefaultTokens.EOS,
                    "unk_token": DefaultTokens.UNK,
                }
        else:
            raise FileNotFoundError(f"{model_path} does not contain vocab.json")
        optim_path = os.path.join(model_path, "optimizer.pt")
        if os.path.exists(optim_path):
            metadata["optim"] = torch.load(optim_path, map_location=torch.device("cpu"), weights_only=True)
    else:
        raise FileNotFoundError(f"{model_path} is not a directory.")

    return metadata


class ModelSaverBase(object):
    """
    Base class for various model saving scenarii.
    Not really used for now, but will be when ConvertModelSaver is properly implemented.
    """

    def __init__(self, model_path, model, config, vocabs, device_id=0, transforms=None):
        self.model_path = model_path
        self.model = model
        self.config = config
        self.vocabs = vocabs
        self.device_id = device_id
        self.transforms = transforms

    def _save(self, *args, **kwargs):
        raise NotImplementedError()


class TrainingModelSaver(ModelSaverBase):
    """Simple model saver to filesystem"""

    def __init__(
        self,
        model_path,
        model,
        config,
        vocabs,
        optim=None,
        keep_checkpoint=-1,
        save_format="pytorch",
        device_id=0,
        transforms=None,
    ):
        self.model_path = model_path
        self.step_dir = None
        self.model = model
        self.config = config
        self.vocabs = vocabs
        self.optim = optim
        self.last_saved_step = None
        self.best_step = None
        self.recovery_state = None
        self.keep_checkpoint = keep_checkpoint
        self.save_format = save_format
        self.device_id = device_id
        self.transforms = transforms

        # we might raise some warning if model_path already exists
        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path, exist_ok=True)

        if keep_checkpoint > 0:
            self.checkpoint_queue = deque([], maxlen=keep_checkpoint)

    def _remove_checkpoint(self, name):
        try:
            shutil.rmtree(Path(self.model_path) / name)
        except FileNotFoundError:
            pass

    def cleanup(self):
        if self.keep_checkpoint > 0:
            if len(self.checkpoint_queue) == self.checkpoint_queue.maxlen:
                oldest = self.checkpoint_queue.popleft()
                if oldest != f"step_{self.best_step}":
                    self._remove_checkpoint(oldest)
            self.checkpoint_queue.append(self.step_dir)

    def save_best(self, step, moving_average=None):
        """Keep the best validation checkpoint in addition to the rolling window."""
        if self.keep_checkpoint == 0:
            return
        previous = self.best_step
        self.save(step, moving_average=moving_average)
        self.best_step = step
        if self.keep_checkpoint > 0 and previous is not None and previous != step:
            name = f"step_{previous}"
            if name not in self.checkpoint_queue:
                self._remove_checkpoint(name)

    def _maybe_lora(self, model):
        if (hasattr(self.config.training, "lora_layers") and len(self.config.training.lora_layers) > 0) or (
            hasattr(self.config.training, "lora_embedding") and self.config.training.lora_embedding
        ):
            model_state_dict = lora_state_dict(model, bias="lora_only")
            for k, v in model.state_dict().items():
                if "estimator" in k:
                    model_state_dict[k] = v
        else:
            model_state_dict = model.state_dict()
        return model_state_dict

    def _tensor_parallel_state_dict(self, model_state_dict, world_size):
        # Move everything to CPU first
        cpu_model_state_dict = {}
        for key, value in model_state_dict.items():
            cpu_model_state_dict[key] = value.cpu()

        # Gather on CPU
        full_model = [None for _ in range(world_size)]
        torch.distributed.all_gather_object(full_model, cpu_model_state_dict)

        full_state_dict = {}
        for key in full_model[0].keys():
            key_2, key_1 = key.split(".")[-2:]
            # All operations on CPU tensors (remove redundant .cpu() calls)
            # we probably should try and improve this to rely on dimensions instead of names
            match key_1, key_2:
                case "lora_A", _ if key_2 in TP_COL_PARALLEL_LAYERS:
                    full_state_dict[key] = sum([full_model[i][key] for i in range(world_size)]) / world_size
                case "lora_A", _ if key_2 in TP_ROW_PARALLEL_LAYERS:
                    full_state_dict[key] = torch.cat([full_model[i][key] for i in range(world_size)], 1)
                case "lora_B", _ if key_2 in TP_COL_PARALLEL_LAYERS:
                    full_state_dict[key] = torch.cat([full_model[i][key] for i in range(world_size)], 0)
                case "lora_B", _ if key_2 in TP_ROW_PARALLEL_LAYERS:
                    # lora_B is replicated for row-parallel layers; take from rank 0
                    full_state_dict[key] = full_model[0][key]
                case _ if key_1 in TP_COL_PARALLEL_LAYERS:
                    full_state_dict[key] = torch.cat([full_model[i][key] for i in range(world_size)], 0)
                case _ if key_1 in TP_ROW_PARALLEL_LAYERS:
                    full_state_dict[key] = torch.cat([full_model[i][key] for i in range(world_size)], 1)
                case _ if key_2 in TP_COL_PARALLEL_LAYERS:
                    full_state_dict[key] = torch.cat([full_model[i][key] for i in range(world_size)], 0)
                case _ if key_2 in TP_ROW_PARALLEL_LAYERS:
                    full_state_dict[key] = torch.cat([full_model[i][key] for i in range(world_size)], 1)
                case _, _:
                    full_state_dict[key] = full_model[0][key]

        return full_state_dict

    def _publish(self, staging, destination):
        """Install stable root aliases, then commit all files with one pointer swap."""
        root = destination.parent
        pending = staging / "latest"
        files = []
        for path in destination.rglob("*"):
            relative = path.relative_to(destination)
            if path.is_dir():
                if (root / relative).is_symlink():
                    raise ValueError(f"Refusing to publish through a directory symlink: {root / relative}")
                (staging / relative).mkdir(parents=True, exist_ok=True)
            else:
                files.append(relative)
        try:
            pending.symlink_to(destination.name, target_is_directory=True)
        except PermissionError:
            # Windows without symlink privileges: stage all copies before
            # touching root files, and roll them back on publication errors.
            for path in files:
                shutil.copy2(destination / path, staging / path)
        else:
            latest = root / "latest"
            # Upgrade legacy step_N/file links without changing their targets
            # while preparing the new aliases.
            previous = root / "optimizer.pt"
            if not latest.is_symlink() and previous.is_symlink():
                old_step = previous.resolve().parent
                if old_step.parent == root.resolve() and old_step.name.startswith("step_"):
                    latest.symlink_to(old_step.name, target_is_directory=True)
            for path in files:
                alias = root / path
                target = Path(os.path.relpath(latest / path, alias.parent))
                if not alias.is_symlink() or alias.readlink() != target:
                    (staging / path).symlink_to(target)
            files.append(Path("latest"))

        backup = staging / ".backup"
        backup.mkdir()
        changed = []
        try:
            for path in files:
                source = staging / path
                if not source.is_symlink() and not source.exists():
                    continue
                alias = root / path
                saved = backup / path
                alias.parent.mkdir(parents=True, exist_ok=True)
                saved.parent.mkdir(parents=True, exist_ok=True)
                if alias.is_symlink():
                    saved.symlink_to(alias.readlink())
                elif alias.exists():
                    try:
                        os.link(alias, saved)
                    except OSError as exc:
                        if exc.errno not in (errno.EPERM, errno.EACCES, errno.ENOTSUP, errno.ENOSYS, errno.EXDEV):
                            raise
                        # Filesystems such as exFAT do not support hard links.
                        shutil.copy2(alias, saved)
                os.replace(source, alias)
                changed.append((alias, saved))
        except BaseException:
            for alias, saved in reversed(changed):
                if saved.is_symlink() or saved.exists():
                    os.replace(saved, alias)
                else:
                    alias.unlink()
            raise

    def _save_optimizer(self):
        optim_data = self.optim.state_dict()
        optim_path = os.path.join(self.model_path, self.step_dir, "optimizer.pt")
        torch.save(optim_data, optim_path)

    def _save_weights(self, model_state_dict):
        # we might implement sharding later
        model_path = os.path.join(self.model_path, self.step_dir, "model.00.safetensors")
        if self.config.model.share_embeddings and "tgt_emb.embeddings.weight" in model_state_dict:
            model_state_dict.pop("tgt_emb.embeddings.weight")
        if self.config.model.share_decoder_embeddings and "generator.weight" in model_state_dict:
            model_state_dict.pop("generator.weight")
        # Freezing controls gradient updates. A fresh model on resume still
        # needs the frozen weights. Adapter-only saves are handled by _maybe_lora.
        save_file(model_state_dict, model_path)

    def _save_vocab(self, config_data):
        if getattr(self.config, "data_type", None) == "audio" and self.config.share_vocab:
            save_vocab(self.vocabs.copy(), self.vocabs["src"], self.step_dir)
            config_data["src_vocab"] = "${MODEL_PATH}/vocab.txt"
            return
        vocab_data = vocabs_to_dict(self.vocabs)
        with open(Path(self.step_dir) / "vocab.json", "w", encoding="utf-8") as f:
            json.dump(vocab_data, f, indent=2, ensure_ascii=False)

    def _save_config(self):
        config_data = recursive_model_fields_set(self.config)
        self._save_vocab(config_data)
        self._save_transforms_artifacts(config_data)
        with open(Path(self.step_dir) / "config.json", "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)

    def _save_transforms_artifacts(self, config_data):
        # Only the saved config should use checkpoint-relative artifact paths.
        for name, transform in (self.transforms or {}).items():
            saved, artifacts = transform._save_artifacts(self.step_dir)
            if artifacts:
                config_data.setdefault("transforms_configs", {})[name] = recursive_model_fields_set(saved)

        alignment = getattr(self.config.model, "alignment_head", None)
        if alignment is not None:
            from eole.models.hf_tokenizer_assets import prepare_alignment_tokenizer

            base = Path(self.transforms["huggingface_tokenize"].path).parent
            prepare_alignment_tokenizer(base / "alignment_tokenizer/tokenizer.json", alignment, self.step_dir)

    # previously _st_save
    def _save(self, step):
        # convert state_dict to lora if needed
        model_state_dict = self._maybe_lora(self.model)

        if torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
        else:
            world_size = 1

        if world_size > 1 and self.config.training.parallel_mode == "tensor_parallel":
            # gather model split across GPUs for tensor parallelism
            model_state_dict = self._tensor_parallel_state_dict(model_state_dict, world_size)

        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            root = Path(self.model_path)
            destination = root / f"step_{step}"
            if destination.exists():
                raise FileExistsError(f"Refusing to overwrite checkpoint {destination}")
            with TemporaryDirectory(dir=root, prefix=".checkpoint-") as tmp:
                staging = Path(tmp)
                checkpoint = staging / destination.name
                checkpoint.mkdir()
                self.step_dir = str(checkpoint.absolute())
                logger.info("Saving checkpoint to %s", destination)
                self._save_optimizer()
                self._save_weights(model_state_dict)
                self._save_config()
                if self.recovery_state is not None:
                    (checkpoint / "recovery.json").write_text(json.dumps(self.recovery_state(step)))
                checkpoint.rename(destination)
                try:
                    self._publish(staging, destination)
                except BaseException:
                    destination.rename(checkpoint)
                    raise
            self.step_dir = destination.name
            self.cleanup()
            # we shall trigger optional saves from transforms here + some default inference config ?
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

    def save(self, step, moving_average=None):
        """Main entry point for model saver

        It wraps the `_save` method with checks and apply `keep_checkpoint`
        related logic
        """

        if self.keep_checkpoint == 0 or step == self.last_saved_step:
            return

        originals = []
        try:
            if moving_average:
                for avg, param in zip(moving_average, self.model.parameters()):
                    originals.append((param, param.data))
                    param.data = avg.data
            self._save(step)
            self.last_saved_step = step
        finally:
            for param, data in originals:
                param.data = data
