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


def _load_eole_model_config(config_path):
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError("Expected a JSON object")
    if "model" not in config and config.get("architectures"):
        return None  # Transformers checkpoint
    model = config.get("model")
    if isinstance(model, dict) and model.get("architecture") == "silero_vad":
        return SileroCheckpointConfig.model_validate(config).model
    config["data"] = {}
    return TrainConfig(**config).model


def _check_architecture(repo, model, expected):
    if expected is not None and model.architecture != expected:
        raise FileNotFoundError(f"{repo} has architecture {model.architecture}, expected {expected}.")


def _hub_error(exc, repo, revision, stage):
    # Keep Hub imports lazy and avoid copying request details or credentials into errors.
    from huggingface_hub.errors import (
        GatedRepoError,
        LocalTokenNotFoundError,
        HFValidationError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
        OfflineModeIsEnabled,
    )

    status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(exc, RevisionNotFoundError):
        reason = "Revision not found. Check the commit SHA."
    elif isinstance(exc, GatedRepoError):
        reason = "Gated repository. Request access and provide a token with read permission."
    elif isinstance(exc, LocalTokenNotFoundError):
        reason = "No local token found. Log in or supply a read token."
    elif isinstance(exc, HFValidationError):
        reason = "Invalid Hub request. Check the repository ID."
    elif status in (401, 403):
        reason = f"Access denied (HTTP {status}). Check the repository ID and token permissions."
    elif isinstance(exc, RepositoryNotFoundError) or status == 404:
        reason = "Repository or file not found. Check the ID and access to private repositories."
    elif status == 429:
        reason = "Hub rate limit reached. Retry later."
    elif status:
        reason = f"Hub returned HTTP {status}."
    elif isinstance(exc, OfflineModeIsEnabled):
        reason = "Hugging Face offline mode is enabled."
    elif isinstance(exc, (ConnectionError, TimeoutError)):
        reason = "Cannot reach the Hub. Check network connectivity."
    else:
        reason = f"{type(exc).__name__}. Check connectivity and Hub access."
    return f"Hugging Face repo {repo} at {revision or 'main'}: {stage} failed. {reason}"


def validate_revision(revision):
    if revision is not None and (not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision)):
        raise ValueError("revision must be a full lowercase 40-character Hugging Face commit SHA")
    return revision


def _snapshot_model(directory, shards):
    """Check the entire remote shard inventory, including header/data lengths."""
    try:
        if not shards or sorted(p.name for p in directory.glob("model.*.safetensors")) != shards:
            return None
        model = _load_eole_model_config(directory / "config.json")
        if model is None:
            return None
        if model.architecture != "silero_vad":
            with (directory / "vocab.json").open(encoding="utf-8") as file:
                if not isinstance(json.load(file), dict):
                    return None
        for name in shards:
            with safe_open(str(directory / name), framework="pt", device="cpu") as weights:
                if not weights.keys():
                    return None
    except (OSError, TypeError, ValueError, SafetensorError):
        return None
    return model


def _cached_snapshot(root, revision, repo, expected_architecture):
    # A legacy cache with only some shards cannot prove which ones are missing.
    try:
        manifest = json.loads((root / f"{revision or 'main'}.json").read_text(encoding="utf-8"))
        sha = validate_revision(manifest["sha"])
        if not sha or (revision and sha != revision):
            return None
        directory = root / sha
        model = _snapshot_model(directory, manifest["shards"])
    except (OSError, TypeError, KeyError, ValueError):
        return None
    if model is None:
        return None
    _check_architecture(repo, model, expected_architecture)
    return str(directory)


def _publish_manifest(root, name, sha, shards):
    with NamedTemporaryFile(mode="w", dir=root, delete=False, encoding="utf-8") as file:
        json.dump({"sha": sha, "shards": shards}, file)
    os.replace(file.name, root / f"{name}.json")


def resolve_preconverted_eole_hf_repo(
    model_name, token=None, revision=None, *, cache_dir=None, expected_architecture=None, allow_transformers=False
):
    """Resolve a converted snapshot. Return None for local paths or non-Eole repositories.

    Prediction can also try the Transformers cache when Hub metadata is unavailable.
    Explicit Hub HTTP errors and malformed Eole checkpoints remain terminal.
    """
    if not model_name or not is_hf_model_id(model_name):
        return None

    validate_revision(revision)
    root = Path(cache_dir or hf_cache_dir(model_name)) / ".eole-snapshots"
    cached = _cached_snapshot(root, revision, model_name, expected_architecture)
    if cached:
        return cached
    try:
        info = model_info(repo_id=model_name, token=token, revision=revision)
    except Exception as exc:
        from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError, HFValidationError

        message = _hub_error(exc, model_name, revision, "metadata lookup")
        manifest = root / f"{revision or 'main'}.json"
        if manifest.exists():
            message += f" Incomplete or invalid Eole cache at {manifest}. Reconnect to refresh it."
        else:
            message += " No cached Eole snapshot for this revision."
        if allow_transformers and not isinstance(exc, (HfHubHTTPError, LocalTokenNotFoundError, HFValidationError)):
            logger.warning("%s Trying the Transformers loader.", message)
            return None
        raise RuntimeError(message) from None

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
        raise RuntimeError(_hub_error(exc, model_name, sha, "config.json download")) from None
    try:
        model = _load_eole_model_config(config_path)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Eole config.json for {model_name} at {sha}.") from exc
    if model is None:
        if allow_transformers:
            return None
        raise ValueError(f"{model_name} at {sha} has no converted Eole model in config.json.")
    _check_architecture(model_name, model, expected_architecture)
    if model.architecture == "silero_vad":
        options["allow_patterns"] = ["config.json", *shards]
    elif "vocab.json" not in files:
        raise ValueError(f"Missing vocab.json in Eole repository {model_name} at {sha}.")

    logger.info("Downloading pre-converted EOLE model %s at %s", model_name, sha)
    try:
        snapshot_download(**options)
    except Exception as exc:
        raise RuntimeError(_hub_error(exc, model_name, sha, "snapshot download")) from None
    downloaded = _snapshot_model(directory, shards)
    if downloaded is None:
        raise RuntimeError(f"Incomplete or invalid EOLE snapshot for {model_name} at {sha} in {directory}")
    _check_architecture(model_name, downloaded, expected_architecture)
    _publish_manifest(root, sha, sha, shards)
    if revision is None:
        _publish_manifest(root, "main", sha, shards)
    return str(directory)
