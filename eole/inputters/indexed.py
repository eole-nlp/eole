"""Committed bucket positions for deterministic local text training."""

import hashlib
import json
from pathlib import Path

from eole.inputters.text_corpus import ParallelCorpus
from eole.utils.misc import RandomShuffler


def indexed_paths(config, corpora):
    """Return local inputs in role order, or None for a non-replayable stream."""
    run = config.training
    if (
        not getattr(run, "indexed_dataset", False)
        or run.world_size != 1
        or len(corpora) != 1
        or run.adjust_corpus_weights
        or run.average_decay
        or run.lora_layers
        or run.lora_embedding
    ):
        return None
    corpus = next(iter(corpora.values()))
    if not isinstance(corpus, ParallelCorpus) or corpus.sco or corpus.align:
        return None
    paths = [corpus.src, corpus.tgt]
    for name in config.data[corpus.id].transforms or []:
        if name == "filtertoolong":
            continue
        if name not in ("bpe", "onmt_tokenize", "sentencepiece", "huggingface_tokenize"):
            return None
        tokenizer = getattr(config.transforms_configs, name)
        if name == "huggingface_tokenize":
            if not tokenizer.path:
                return None
            paths.append(tokenizer.path)
            continue
        if tokenizer.src_subword_alpha or tokenizer.tgt_subword_alpha:
            return None
        paths.extend(
            [
                tokenizer.src_subword_model,
                tokenizer.tgt_subword_model,
                tokenizer.src_subword_vocab,
                tokenizer.tgt_subword_vocab,
            ]
        )
    paths = [p for p in paths if p]
    if not paths or not all(isinstance(p, str) and Path(p).is_file() for p in paths):
        return None
    return paths


def input_identity(dataset, paths):
    corpus = next(iter(dataset.corpora.values()))
    transforms = dataset.corpora_info[corpus.id].transforms or []
    digests = {}
    for path in paths:
        if path and path not in digests:
            with Path(path).open("rb") as stream:
                digests[path] = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(
        corpus=corpus.id,
        transforms=transforms,
        inputs=[digests[path] for path in paths if path],
        workers=dataset.num_workers,
    )


class BucketReader:
    """Worker-local position immediately before the first raw example of a bucket."""

    def __init__(self, dataset, worker, saved):
        self.worker = worker
        self.files = None
        self.skip = 0
        self.position = dict(line=0, local=0, src=0, tgt=0)
        if saved:
            self.position = saved["position"]
            self.skip = saved["consumed"]
            dataset.bucket_idx = saved["bucket"]
            version, keys, cached = json.loads(saved["shuffle"])
            dataset.random_shuffler = RandomShuffler((version, tuple(keys), cached))

    def open(self, src, tgt):
        self.files = src, tgt
        src.seek(self.position["src"])
        if tgt is not None:
            tgt.seek(self.position["tgt"])
        self.line = self.position["line"]
        self.local = self.position["local"]
        # Subsequent passes through the corpus always start at the beginning.
        self.position = dict(line=0, local=0, src=0, tgt=0)

    def start_bucket(self, dataset, size):
        if self.files:
            src, tgt = self.files
            position = dict(
                line=self.line, local=self.local, src=src.tell(), tgt=tgt.tell() if tgt is not None else None
            )
        else:
            position = self.position
        # A string keeps DataLoader from recursively converting 625 RNG integers per batch.
        self.start = dict(
            worker=self.worker,
            position=position,
            bucket=dataset.bucket_idx,
            size=size,
            shuffle=json.dumps(dataset.random_shuffler.random_state),
        )


class IndexedIterator:
    """Commit only what reached the optimizer, independently of worker prefetch."""

    def __init__(self, dataset, loader, paths):
        self.identity = input_identity(dataset, paths)
        self.dataset = dataset
        self.loader = loader
        self.cursors = [None] * max(1, dataset.num_workers)
        self.next_worker = 0

    def __iter__(self):
        # DataLoader dispatches to physical worker zero first on every launch.
        self.dataset.resume_workers = (self.next_worker, self.cursors.copy())
        if not self.dataset.num_workers:
            self.dataset._init_datasets(0)
        pending = self.cursors.copy()
        for batch, bucket in self.loader:
            cursor = batch.pop("_bucket_cursor")
            worker = cursor["worker"]
            pending[worker] = cursor
            batch["_cursor"] = (pending.copy(), (worker + 1) % len(pending))
            yield batch, bucket

    def commit(self, batch):
        self.cursors, self.next_worker = batch["_cursor"]

    def state_dict(self):
        return dict(identity=self.identity, cursors=self.cursors, next_worker=self.next_worker)

    def load_state_dict(self, state):
        if self.identity != state.get("identity"):
            raise ValueError("Indexed resume requires unchanged input files, transforms and worker count")
        cursors, worker = state["cursors"], state["next_worker"]
        if len(cursors) != len(self.cursors) or not 0 <= worker < len(cursors):
            raise ValueError("Invalid indexed worker state")
        for i, cursor in enumerate(cursors):
            if cursor is not None and (cursor["worker"] != i or not 0 < cursor["consumed"] <= cursor["size"]):
                raise ValueError("Invalid indexed bucket cursor")
        self.cursors, self.next_worker = cursors, worker
