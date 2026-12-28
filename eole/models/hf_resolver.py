import fnmatch
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from safetensors import SafetensorError, safe_open

from eole.config.run import TrainConfig
from eole.config.vad import SileroCheckpointConfig
from eole.utils.logging import logger


# The Hub client is imported on first use: resolving a local checkpoint must not
# pull huggingface_hub, which imports requests and warns about installed versions
# that have nothing to do with the run. The names stay module-level so tests and
# callers can still patch them.
def hf_hub_download(*args, **kwargs):
    """Download one file from the Hub, importing huggingface_hub on first use."""
    from huggingface_hub import hf_hub_download as download

    return download(*args, **kwargs)


def model_info(*args, **kwargs):
    """Get the file inventory and immutable revision in a single request."""
    from huggingface_hub import model_info as info

    return info(*args, **kwargs)


def snapshot_download(*args, **kwargs):
    """Download a Hub snapshot, importing huggingface_hub on first use."""
    from huggingface_hub import snapshot_download as download_snapshot

    return download_snapshot(*args, **kwargs)


def is_hf_model_id(model_path):
    """Return True if model_path should be treated as a Hugging Face model ID.

    A path is treated as an HF model ID when it is relative, contains a slash,
    and does not exist on the local filesystem. This avoids misclassifying
    absolute or existing local model directories as Hub IDs.
    """
    s = str(model_path)
    if os.path.isabs(s) or s.startswith("."):
        return False
    return "/" in s and not os.path.exists(s)


def is_hf_model_directory(model_path, config=None):
    """Recognize a local Transformers snapshot by its config and weight files."""
    if config is None:
        try:
            with open(os.path.join(model_path, "config.json"), encoding="utf-8") as file:
                config = json.load(file)
        except (OSError, ValueError):
            return False
    return (
        isinstance(config, dict)
        and bool(config.get("architectures"))
        and "model" not in config
        and any(
            os.path.isfile(os.path.join(model_path, filename))
            for filename in (
                "model.safetensors.index.json",
                "model.safetensors",
                "pytorch_model.bin.index.json",
                "pytorch_model.bin",
            )
        )
    )


def hf_cache_dir(model_id):
    slug = model_id.replace("/", "--").replace("\\", "--")
    return os.path.join(os.path.expanduser("~"), ".cache", "eole", "hf", slug)


def _load_eole_model_config(config_path, expected_architecture=None):
    try:
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
        model = config.get("model")
        architecture = model.get("architecture") if isinstance(model, dict) else None
        if expected_architecture is not None and architecture != expected_architecture:
            return None
        if architecture == "silero_vad":
            return SileroCheckpointConfig.model_validate(config).model
        config["data"] = {}
        return TrainConfig(**config).model
    except Exception as exc:
        logger.debug("Invalid EOLE config at %s: %s", config_path, exc)
        return None


def validate_revision(revision):
    if revision is not None and (not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision)):
        raise ValueError("revision must be a full lowercase 40-character Hugging Face commit SHA")
    return revision


def _complete_snapshot(directory, shards, expected_architecture=None):
    """Check the entire remote shard inventory, including header/data lengths."""
    try:
        if not shards or sorted(p.name for p in directory.glob("model.*.safetensors")) != shards:
            return False
        model = _load_eole_model_config(directory / "config.json", expected_architecture)
        if model is None:
            return False
        if model.architecture != "silero_vad":
            with (directory / "vocab.json").open(encoding="utf-8") as file:
                if not isinstance(json.load(file), dict):
                    return False
        for name in shards:
            with safe_open(str(directory / name), framework="pt", device="cpu") as weights:
                if not weights.keys():
                    return False
    except (OSError, ValueError, SafetensorError):
        return False
    return True


def _cached_snapshot(root, revision, expected_architecture=None):
    # A legacy cache with only some shards cannot prove which ones are missing.
    try:
        manifest = json.loads((root / f"{revision or 'main'}.json").read_text(encoding="utf-8"))
        sha = validate_revision(manifest["sha"])
        if not sha or (revision and sha != revision):
            return None
        directory = root / sha
        if _complete_snapshot(directory, manifest["shards"], expected_architecture):
            return str(directory)
    except (OSError, TypeError, KeyError, ValueError):
        pass
    return None


def _publish_manifest(root, name, sha, shards):
    with NamedTemporaryFile(mode="w", dir=root, delete=False, encoding="utf-8") as file:
        json.dump({"sha": sha, "shards": shards}, file)
    os.replace(file.name, root / f"{name}.json")


def resolve_preconverted_eole_hf_repo(
    model_name, token=None, revision=None, *, cache_dir=None, expected_architecture=None
):
    if not model_name or not is_hf_model_id(model_name):
        return None

    validate_revision(revision)
    root = Path(cache_dir or hf_cache_dir(model_name)) / ".eole-snapshots"
    cached = _cached_snapshot(root, revision, expected_architecture)
    if cached:
        return cached
    try:
        info = model_info(repo_id=model_name, token=token, revision=revision)
    except Exception as exc:
        logger.debug("Could not inspect Hugging Face repo %s: %s", model_name, exc)
        return None

    files = [item.rfilename for item in info.siblings]
    shards = sorted(name for name in files if fnmatch.fnmatch(name, "model.*.safetensors") and "/" not in name)
    if "config.json" not in files or not shards:
        return None
    sha = validate_revision(info.sha)
    if not sha or (revision and sha != revision):
        raise RuntimeError(f"Unexpected Hugging Face revision for {model_name}: {sha}")
    directory = root / sha
    directory.mkdir(parents=True, exist_ok=True)
    options = dict(repo_id=model_name, token=token, revision=sha, local_dir=str(directory))
    try:
        config_path = hf_hub_download(filename="config.json", **options)
    except Exception as exc:
        raise RuntimeError(f"Hugging Face repo {model_name} config validation failed.") from exc
    model = _load_eole_model_config(config_path, expected_architecture)
    if model is None:
        return None
    if model.architecture == "silero_vad":
        options["allow_patterns"] = ["config.json", *shards]
    elif "vocab.json" not in files:
        return None

    logger.info("Downloading pre-converted EOLE model %s at %s", model_name, sha)
    try:
        snapshot_download(**options)
    except Exception as exc:
        raise RuntimeError(f"Hugging Face repo {model_name} download failed.") from exc
    if not _complete_snapshot(directory, shards, expected_architecture):
        raise RuntimeError(f"Incomplete or invalid EOLE snapshot for {model_name} at {sha} in {directory}")
    _publish_manifest(root, sha, sha, shards)
    if revision is None:
        _publish_manifest(root, "main", sha, shards)
    return str(directory)
