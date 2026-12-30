"""Committed bucket positions for deterministic parallel text training."""

import hashlib
import json
from pathlib import Path

from eole.inputters.text_corpus import ParallelCorpus
from eole.utils.misc import RandomShuffler


def input_identity(config, dataset):
    if config.training.world_size != 1 or len(dataset.corpora) != 1 or dataset.adjust_corpus_weights:
        raise ValueError("Indexed training requires one rank and one parallel corpus")
    corpus = next(iter(dataset.corpora.values()))
    if not isinstance(corpus, ParallelCorpus) or not corpus.tgt or corpus.sco or corpus.align:
        raise ValueError("Indexed training requires paired local text without scores or alignments")
    paths = [corpus.src, corpus.tgt]
    if not all(isinstance(path, str) and Path(path).is_file() for path in paths):
        raise ValueError("Indexed training requires seekable local text files")
    transforms = dataset.corpora_info[corpus.id].transforms or []
    if set(transforms) - {"bpe", "filtertoolong"}:
        raise ValueError("Indexed training supports deterministic BPE and length filtering")
    if "bpe" in transforms:
        bpe = config.transforms_configs.bpe
        if bpe.src_subword_alpha or bpe.tgt_subword_alpha:
            raise ValueError("Indexed training requires BPE dropout disabled")
        paths.extend([bpe.src_subword_model, bpe.tgt_subword_model, bpe.src_subword_vocab, bpe.tgt_subword_vocab])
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
        tgt.seek(self.position["tgt"])
        self.line = self.position["line"]
        self.local = self.position["local"]
        # Subsequent passes through the corpus always start at the beginning.
        self.position = dict(line=0, local=0, src=0, tgt=0)

    def start_bucket(self, dataset, size):
        if self.files:
            src, tgt = self.files
            position = dict(line=self.line, local=self.local, src=src.tell(), tgt=tgt.tell())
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

    def __init__(self, config, dataset, loader):
        self.identity = input_identity(config, dataset)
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
