"""Bound the work submitted per translation call and persist completed batches."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import TypeAdapter


def _save(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def translate_batches(sources, translate, *, chunk_size, on_progress, checkpoint_dir, identity):
    """Keep ordered results in memory, committing each successful chunk before notification."""
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if on_progress is not None and not callable(on_progress):
        raise ValueError("on_progress must be callable")
    if checkpoint_dir is not None:
        from eole.api.translation import TranslationResult

        directory = Path(checkpoint_dir)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        adapter = TypeAdapter(list[TranslationResult])
        manifest = directory / "document.json"
        signature = hashlib.sha256(json.dumps([1, chunk_size, identity()], ensure_ascii=False).encode()).hexdigest()
        if manifest.exists():
            if json.loads(manifest.read_bytes()) != signature:
                raise ValueError("Document or translation settings changed. Use a new checkpoint directory.")
        elif any(directory.iterdir()):
            raise ValueError("Expected an empty document checkpoint directory")
        else:
            _save(manifest, json.dumps(signature).encode())

    results = []
    for start in range(0, len(sources), chunk_size):
        batch = sources[start : start + chunk_size]
        path = directory / f"batch-{start}.json" if checkpoint_dir is not None else None
        restored = path is not None and path.exists()
        rows = adapter.validate_json(path.read_bytes(), strict=True) if restored else translate(batch)
        if [row.source for row in rows] != batch:
            raise ValueError(f"Unexpected document results at segment {start + 1}")
        if path is not None and not restored:
            _save(path, adapter.dump_json(rows))
        results.extend(rows)
        if on_progress is not None:
            on_progress(len(results), len(sources))
    return results
