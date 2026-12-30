"""Module that contain iterator used for dynamic data."""

from collections import Counter
from itertools import cycle

import torch
from eole.constants import CorpusTask, ModelType
from eole.inputters.text_corpus import get_corpora, build_corpora_iters
from eole.inputters.text_utils import (
    text_sort_key,
    transform_bucket,
    Numericalizer,
    tensorify,
)
from eole.config.data import Dataset
from eole.utils.logging import init_logger, logger
from eole.utils.misc import RandomShuffler, get_device
from torch.utils.data import DataLoader


def _resolve_numericalizer_model_type(model_config):
    """Return the ModelType to use for text numericalization.

    Vision-encoder + text-decoder models (e.g. Qwen-VL) have
    ``model_type == ENCODER_DECODER`` at the config level, but their text
    tokens are processed exclusively by the decoder.  Using
    ``_handle_encoder_decoder`` in the Numericalizer would prepend a
    decoder-start token *and* append EOS to the target, making ``len(tgt)``
    differ from ``len(src)`` and breaking ``GeneratorLM._score_target``.
    For those models we therefore use ``ModelType.DECODER`` semantics so the
    Numericalizer mirrors the decoder-only numericalization path.
    """
    encoder = getattr(model_config, "encoder", None)
    encoder_type = getattr(encoder, "encoder_type", None)
    if encoder_type == "vision":
        return ModelType.DECODER
    return getattr(model_config, "model_type", None)


class MixingStrategy(object):
    """Mixing strategy that should be used in Data Iterator."""

    def __init__(self, iterables, weights):
        """Initilize neccessary attr."""
        self._valid_iterable(iterables, weights)
        self.iterables = iterables
        self.weights = weights

    def _valid_iterable(self, iterables, weights):
        iter_keys = iterables.keys()
        weight_keys = weights.keys()
        if iter_keys != weight_keys:
            raise ValueError(f"keys in {iterables} & {weights} should be equal.")

    def __iter__(self):
        raise NotImplementedError


class SequentialMixer(MixingStrategy):
    """Generate data sequentially from `iterables` which is exhaustible."""

    def _iter_datasets(self):
        for ds_name, ds_weight in self.weights.items():
            for _ in range(ds_weight):
                yield ds_name

    def __iter__(self):
        for ds_name in self._iter_datasets():
            iterable = self.iterables[ds_name]
            yield from iterable


class WeightedMixer(MixingStrategy):
    """A mixing strategy that mix data weightedly and iterate infinitely."""

    def __init__(self, iterables, weights, worker_id=None):
        super().__init__(iterables, weights)
        self._iterators = {}
        self._counts = {}
        self._empty_since = None
        if worker_id == 0 and not logger.handlers:  # preserve rank-specific logging in the training process
            init_logger()
        for ds_name in self.iterables.keys():
            self._reset_iter(ds_name)

    def _logging(self):
        """Report corpora loading statistics."""
        msgs = []
        for ds_name, ds_count in self._counts.items():
            msgs.append(f"\t\t\t* {ds_name}: {ds_count}")
        logger.info("Weighted corpora loaded so far:\n" + "\n".join(msgs))

    def _reset_iter(self, ds_name):
        self._iterators[ds_name] = iter(self.iterables[ds_name])
        self._counts[ds_name] = self._counts.get(ds_name, 0) + 1
        self._logging()

    def _iter_datasets(self):
        for ds_name, ds_weight in self.weights.items():
            for _ in range(ds_weight):
                yield ds_name

    def update(self, raw, kept):
        # A bucket can be empty, but do not spin forever if every corpus is filtered.
        if kept:
            self._empty_since = None
        elif self._empty_since is None:
            self._empty_since = self._counts.copy()
        elif all(self._counts[n] - self._empty_since[n] >= 2 for n, weight in self.weights.items() if weight > 0):
            raise ValueError("No training examples survived a complete pass through any corpus")

    def _sampling_order(self):
        return cycle(self._iter_datasets())

    def __iter__(self):
        for ds_name in self._sampling_order():
            iterator = self._iterators[ds_name]
            try:
                item = next(iterator)
            except StopIteration:
                self._reset_iter(ds_name)
                iterator = self._iterators[ds_name]
                item = next(iterator)
            yield item


class AdaptiveWeightedMixer(WeightedMixer):
    """Estimate per-corpus survival rates and compensate on subsequent training buckets."""

    def __init__(self, iterables, weights, worker_id=None):
        super().__init__(iterables, weights, worker_id)
        self.adjusted = {name: weight for name, weight in weights.items() if weight > 0}
        if not self.adjusted:
            raise ValueError("Adaptive sampling requires a positive corpus weight")
        self.retention = {}
        self.last_success = self._counts.copy()

    def update(self, raw, kept):
        super().update(raw, kept)
        sampled = Counter(cid for _, _, cid in raw)
        retained = Counter(ex["cid"] for ex in kept)
        for name, count in sampled.items():
            rate = retained[name] / count
            if retained[name]:
                self.last_success[name] = self._counts[name]
            elif self._counts[name] - self.last_success[name] >= 2:
                self.retention.pop(name, None)
                self.adjusted[name] = self.weights[name]
                continue
            # Smooth noisy buckets. Probe a fully rejected corpus at its original
            # weight and bound oversampling when only a few examples survive.
            previous = self.retention.get(name, rate)
            rate = self.retention[name] = 0.8 * previous + 0.2 * rate
            self.adjusted[name] = self.weights[name] / max(rate, 0.05) if rate else self.weights[name]

    def _sampling_order(self):
        # Smooth weighted round robin carries fractional shares across buckets.
        credit = dict.fromkeys(self.adjusted, 0.0)
        while True:
            total = sum(self.adjusted.values())
            for name, weight in self.adjusted.items():
                credit[name] += weight / total
            selected = max(credit, key=credit.get)
            credit[selected] -= 1
            yield selected


class DynamicDatasetIter(torch.utils.data.IterableDataset):
    """Yield batch from (multiple) plain text corpus.

    Args:
        corpora (dict[str, ParallelCorpus]): collections of corpora to iterate;
        corpora_info (dict[str, dict]): corpora infos correspond to corpora;
        transforms (dict[str, Transform]): transforms may be used by corpora;
        vocabs (dict[str, Vocab]): vocab dict for convert corpora into Tensor;
        task (str): CorpusTask.TRAIN/VALID/INFER;
        batch_type (str): batching type to count on, choices=[tokens, sents];
        batch_size (int): numbers of examples in a batch;
        batch_size_multiple (int): make batch size multiply of this;
        data_type (str): input data type, currently only text;
        bucket_size (int): accum this number of examples in a dynamic dataset;
        bucket_size_init (int): initialize the bucket with this
        amount of examples;
        bucket_size_increment (int): increment the bucket
        size with this amount of examples;
        skip_empty_level (str): security level when encouter empty line;
        stride (int): iterate data files with this stride;
        offset (int): iterate data files with this offset.

    Attributes:
        sort_key (function): functions define how to sort examples;
        mixer (MixingStrategy): the strategy to iterate corpora.
    """

    def __init__(
        self,
        corpora,
        corpora_info,
        transforms,
        vocabs,
        task,
        batch_type,
        batch_size,
        batch_size_multiple,
        data_type="text",
        bucket_size=2048,
        bucket_size_init=-1,
        bucket_size_increment=0,
        device=torch.device("cpu"),
        skip_empty_level="warning",
        stride=1,
        offset=0,
        score_threshold=0,
        left_pad=False,
        model_type=None,
        image_patch_size=16,
        image_size=1024,
        adapter="llava",
        pooling_kernel_size=1,
        mm_tokens_per_image=280,
        sample_rate=16000,
        num_mel_bins=80,
        n_fft=400,
        hop_length=160,
        chunk_length=30,
        adjust_corpus_weights=False,
        audio_features=None,
        audio_target=None,
    ):
        super(DynamicDatasetIter).__init__()
        self.corpora = corpora
        self.transforms = transforms
        self.vocabs = vocabs
        self.corpora_info = corpora_info
        self.task = task
        self.init_iterators = False
        self.batch_size = batch_size
        self.batch_type = batch_type
        self.batch_size_multiple = batch_size_multiple
        self.sort_key = text_sort_key
        self.bucket_size = bucket_size
        self.bucket_size_init = bucket_size_init
        self.bucket_size_increment = bucket_size_increment
        self.device = device
        self.data_type = data_type
        if stride <= 0:
            raise ValueError(f"Invalid argument for stride={stride}.")
        self.stride = stride
        self.offset = offset
        self.score_threshold = score_threshold
        self.adjust_corpus_weights = adjust_corpus_weights
        if skip_empty_level not in ["silent", "warning", "error"]:
            raise ValueError(f"Invalid argument skip_empty_level={skip_empty_level}")
        self.skip_empty_level = skip_empty_level
        self.random_shuffler = RandomShuffler()
        self.reader = None
        self.resume_workers = None
        self.bucket_idx = 0
        # TODO: we might want to enable some hybrid mode (default left_pad True for LM, else False)
        if task != CorpusTask.TRAIN and left_pad:
            self.left_pad = True
        else:
            self.left_pad = False
        self.model_type = model_type
        self.image_patch_size = image_patch_size
        self.image_size = image_size
        self.adapter = adapter
        self.pooling_kernel_size = pooling_kernel_size
        self.mm_tokens_per_image = mm_tokens_per_image
        self.sample_rate = sample_rate
        self.num_mel_bins = num_mel_bins
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.chunk_length = chunk_length
        self.audio_features = audio_features
        self.audio_target = audio_target
        self.numericalizer = Numericalizer(self.vocabs, model_type=self.model_type, task=self.task)

    @classmethod
    def from_config(
        cls,
        corpora,
        transforms,
        vocabs,
        config,
        task,
        device,
        stride=1,
        offset=0,
        model_type=None,
    ):
        """Initilize `DynamicDatasetIter` with options parsed from `opt`."""
        from eole.config.run import PredictConfig

        # patch for now, might do better later
        if isinstance(config, PredictConfig):
            running_config = config
        else:
            running_config = config.training

        corpora_info = {}
        batch_size = running_config.valid_batch_size if (task == CorpusTask.VALID) else running_config.batch_size
        # we might want to define proper infer/train classes instead of these conditions
        if task != CorpusTask.INFER:
            if running_config.batch_size_multiple is not None:
                batch_size_multiple = running_config.batch_size_multiple
            else:
                batch_size_multiple = 8 if running_config.compute_dtype == "fp16" else 1
            corpora_info = config.data
            bucket_size = running_config.bucket_size  # this should be in data rather than training?
            bucket_size_init = running_config.bucket_size_init
            bucket_size_increment = running_config.bucket_size_increment
            skip_empty_level = config.skip_empty_level
        else:
            batch_size_multiple = 1
            corpora_info[CorpusTask.INFER] = Dataset()
            corpora_info[CorpusTask.INFER].transforms = config.transforms
            corpora_info[CorpusTask.INFER].weight = 1
            # Audio inference preserves input order and need not buffer a corpus of raw waveforms.
            bucket_size = batch_size if running_config.data_type == "audio" else 16384
            bucket_size_init = -1
            bucket_size_increment = 0
            skip_empty_level = getattr(config, "skip_empty_level", "warning")
        try:
            image_patch_size = config.model.encoder.patch_size * config.model.spatial_merge_size
        except AttributeError:
            image_patch_size = 16
        try:
            image_size = config.model.encoder.image_size
        except AttributeError:
            image_size = 0
        encoder = getattr(config.model, "encoder", None)
        pooling_kernel_size = getattr(encoder, "pooling_kernel_size", 1)
        mm_tokens_per_image = getattr(encoder, "mm_tokens_per_image", 280)
        # Whisper stores its feature settings on the encoder.
        audio_features = getattr(config.model, "audio_features", None)
        audio_target = None
        if audio_features is not None and task != CorpusTask.INFER:
            from eole.inputters.audio_utils import TranscriptionTarget

            audio_target = TranscriptionTarget(config, vocabs, transforms)
            for name, corpus in corpora.items():
                if "huggingface_tokenize" not in corpora_info[name].transforms:
                    raise ValueError(f"{name}: Cohere Transcribe requires huggingface_tokenize on plain transcripts.")
                corpus.validate_transcriptions(audio_features, transforms["huggingface_tokenize"], audio_target)
        audio = audio_features or encoder
        sample_rate = getattr(audio, "sample_rate", 16000)
        num_mel_bins = getattr(encoder, "num_mel_bins", 80)
        n_fft = getattr(audio, "n_fft", 400)
        hop_length = getattr(audio, "hop_length", 160)
        chunk_length = getattr(audio, "chunk_length", 30)
        return cls(
            corpora,
            corpora_info,
            transforms,
            vocabs,
            task,
            running_config.batch_type,
            batch_size,
            batch_size_multiple,
            data_type=running_config.data_type,  # this is not super clear
            bucket_size=bucket_size,
            bucket_size_init=bucket_size_init,
            bucket_size_increment=bucket_size_increment,
            device=device,
            skip_empty_level=skip_empty_level,
            stride=stride,
            offset=offset,
            adjust_corpus_weights=task == CorpusTask.TRAIN and running_config.adjust_corpus_weights,
            score_threshold=0 if isinstance(config, PredictConfig) else running_config.score_threshold,
            left_pad=getattr(config.model, "left_pad", False),
            model_type=model_type if model_type is not None else _resolve_numericalizer_model_type(config.model),
            image_patch_size=image_patch_size,
            image_size=image_size,
            adapter=getattr(config.model, "adapter", None),
            pooling_kernel_size=pooling_kernel_size,
            mm_tokens_per_image=mm_tokens_per_image,
            sample_rate=sample_rate,
            num_mel_bins=num_mel_bins,
            n_fft=n_fft,
            hop_length=hop_length,
            chunk_length=chunk_length,
            audio_features=audio_features,
            audio_target=audio_target,
        )

    def _init_datasets(self, worker_id):
        if self.resume_workers is not None:
            from eole.inputters.indexed import BucketReader

            first, cursors = self.resume_workers
            worker_id = (worker_id + first) % len(cursors)
            saved = cursors[worker_id]
            self.reader = BucketReader(self, worker_id, saved)
            next(iter(self.corpora.values())).reader = self.reader
            if saved:
                self.bucket_size_init = saved["size"]
        if self.num_workers > 0:
            stride = self.stride * self.num_workers
            offset = self.offset * self.num_workers + worker_id
        else:
            stride = self.stride
            offset = self.offset
        datasets_iterables = build_corpora_iters(
            self.corpora,
            self.transforms,
            self.corpora_info,
            skip_empty_level=self.skip_empty_level,
            stride=stride,
            offset=offset,
            image_patch_size=self.image_patch_size,
            image_size=self.image_size,
            adapter=self.adapter,
            pooling_kernel_size=self.pooling_kernel_size,
            mm_tokens_per_image=self.mm_tokens_per_image,
            sample_rate=self.sample_rate,
            num_mel_bins=self.num_mel_bins,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            chunk_length=self.chunk_length,
            audio_features=self.audio_features,
        )
        datasets_weights = {ds_name: int(self.corpora_info[ds_name].weight) for ds_name in datasets_iterables.keys()}
        if self.task == CorpusTask.TRAIN:
            mixer = AdaptiveWeightedMixer if self.adjust_corpus_weights else WeightedMixer
            self.mixer = mixer(datasets_iterables, datasets_weights, worker_id=worker_id)
        else:
            self.mixer = SequentialMixer(datasets_iterables, datasets_weights)
        self.init_iterators = True

    def _numericalize_bucket(self, tuple_bucket):
        """
        Transform and numericalize a bucket of examples.

        Args:
            tuple_bucket: Raw examples from corpus

        Returns:
            List of numericalized examples
        """
        if self.data_type == "audio" and self.task == CorpusTask.INFER:
            return [ex for ex, _transform, _cid in tuple_bucket]

        transformed_bucket = transform_bucket(self.task, tuple_bucket, self.score_threshold) or []
        if isinstance(self.mixer, WeightedMixer):
            self.mixer.update(tuple_bucket, transformed_bucket)

        if self.data_type == "audio":
            results = []
            for example in transformed_bucket:
                if example is not None:
                    mel = example.pop("mel", None)
                    if self.audio_target is not None:
                        self.audio_target(example)
                    example = self.numericalizer(example)
                    example["src"] = {"src": mel, "src_type": "mel"}
                    results.append(example)
            return results

        # Maybe we could put numericalization in the tokenize transform but we still need to handle special tokens
        return [self.numericalizer(example) for example in transformed_bucket if example is not None]

    def _bucketing(self):
        """
        Accumulate examples into buckets, numericalize, and yield with indices.

        Yields:
            Tuple of (bucket, bucket_idx) where bucket is list of numericalized examples
        """
        bucket = []
        current_bucket_size = self.bucket_size_init if self.bucket_size_init > 0 else self.bucket_size

        if self.reader:
            self.reader.start_bucket(self, current_bucket_size)
        for example in self.mixer:
            bucket.append(example)

            if len(bucket) == current_bucket_size:
                yield (self._numericalize_bucket(bucket), self.bucket_idx)
                self.bucket_idx += 1
                bucket = []

                # Increment bucket size if needed
                if current_bucket_size < self.bucket_size:
                    current_bucket_size = min(current_bucket_size + self.bucket_size_increment, self.bucket_size)

                if self.reader:
                    self.reader.start_bucket(self, current_bucket_size)

        # Yield remaining examples
        if bucket:
            yield (self._numericalize_bucket(bucket), self.bucket_idx)

    def _calculate_batch_size(self, num_sents, max_len):
        """Calculate batch size based on batch_type."""
        if self.batch_type == "sents":
            return num_sents
        elif self.batch_type == "tokens":
            return num_sents * max_len
        else:
            raise ValueError(f"Invalid batch_type={self.batch_type}")

    def _get_max_length(self, example):
        """Get maximum sequence length between src and tgt."""
        if example.get("tgt") is not None:
            return max(len(example["src"]["src_ids"]), len(example["tgt"]["tgt_ids"]))
        return len(example["src"]["src_ids"])

    def _should_deduplicate(self, src_text, seen):
        """Check if example should be included based on deduplication logic."""
        if self.task == CorpusTask.TRAIN:
            if src_text in seen:
                return False
            seen.add(src_text)
        return True

    def batch_iter(self, data, batch_size, batch_type="sents", batch_size_multiple=1):
        """
        Yield batches from data, with each batch size a multiple of batch_size_multiple.

        Args:
            data: Iterable of (example, index) tuples
            batch_size: Target batch size
            batch_type: "sents" or "tokens"
            batch_size_multiple: Batch size must be multiple of this

        Yields:
            List of (example, index) tuples forming a batch
        """
        minibatch = []
        max_len = 0
        seen = set()

        # A right-padded LM splits longer prompts at the shortest prompt
        # and treats the suffix as a forced generation prefix. That changes
        # its output when sharding changes neighbours. Inputs are already
        # sorted by length, so keep complete prompts together for generation.
        group_prompts = self.task == CorpusTask.INFER and self.model_type == ModelType.DECODER and not self.left_pad
        for example, index in data:
            if group_prompts and minibatch and example.get("tgt") is None and len(example["src"]["src_ids"]) != max_len:
                yield minibatch
                minibatch = []
                max_len = 0

            # assert isinstance(example["src"]["src"], list), "Example is not tokenized"
            src_text = " ".join(example["src"]["src"])

            # Skip duplicates during training
            if not self._should_deduplicate(src_text, seen):
                continue

            minibatch.append((example, index))
            max_len = max(self._get_max_length(example), max_len)
            current_size = self._calculate_batch_size(len(minibatch), max_len)

            if current_size >= batch_size:
                # Calculate overflow
                overflow_count = 1 if current_size > batch_size else 0
                if batch_size_multiple > 1:
                    overflow_count += (len(minibatch) - overflow_count) % batch_size_multiple

                if overflow_count == 0:
                    # Perfect fit
                    yield minibatch
                    minibatch, max_len, seen = [], 0, set()
                else:
                    # Handle overflow
                    if overflow_count == len(minibatch):
                        logger.warning(
                            f"Batch will be filled to {batch_size_multiple}, " f"may exceed {batch_size} tokens"
                        )
                    else:
                        # Yield batch without overflow items
                        yield minibatch[:-overflow_count]

                        # Keep overflow items for next batch
                        minibatch = minibatch[-overflow_count:]
                        max_len = max(self._get_max_length(ex) for ex, _ in minibatch)
                        seen = set()

        # Yield remaining examples
        if minibatch:
            yield minibatch

    def __iter__(self):
        """Main iteration logic: bucket -> sort -> batch -> tensorify."""
        if self.data_type == "audio":
            yield from self._iter_audio()
        else:
            yield from self._iter_text()

    def _iter_text(self):
        """Standard text/image iteration: bucket -> sort -> batch -> tensorify."""
        for bucket, bucket_idx in self._bucketing():
            # Add indices and sort by length
            # Keep order as (example, index) to match existing code expectations
            indexed_bucket = [(ex, idx) for idx, ex in enumerate(bucket)]
            indexed_bucket.sort(key=lambda x: self.sort_key(x[0]))

            # Create batches
            batches = list(
                self.batch_iter(
                    indexed_bucket,
                    self.batch_size,
                    batch_type=self.batch_type,
                    batch_size_multiple=self.batch_size_multiple,
                )
            )

            # Shuffle batches during training
            if self.task == CorpusTask.TRAIN:
                batches = self.random_shuffler(batches)

            if self.reader and self.reader.skip > len(batches):
                raise ValueError("Indexed cursor exceeds rebuilt bucket")
            for number, batch in enumerate(batches, 1):
                if self.reader and number <= self.reader.skip:
                    continue
                # Sort within batch for packed RNN (training only)
                if self.task == CorpusTask.TRAIN:
                    batch.sort(key=lambda x: self.sort_key(x[0]), reverse=True)

                # Convert to tensors
                tensor_batch = tensorify(self.vocabs, batch, self.device, self.left_pad)
                if self.reader:
                    tensor_batch["_bucket_cursor"] = dict(self.reader.start, consumed=number)
                yield (tensor_batch, bucket_idx)
            if self.reader:
                self.reader.skip = 0

    def _iter_audio(self):
        """Audio iteration with training and inference paths.

        Training/validation: group by mel length for variable clips, target length for fixed windows.
        Inference: group ``batch_size`` waveforms per batch for timestamp-seeking.
        """
        if self.task == CorpusTask.INFER:
            from eole.inputters.audio_utils import tensorify_audio

            for bucket, bucket_idx in self._bucketing():
                indexed_bucket = [(ex, idx) for idx, ex in enumerate(bucket)]
                for minibatch in self._audio_batch_iter(indexed_bucket, self.batch_size):
                    tensor_batch = tensorify_audio(minibatch, self.device)
                    yield (tensor_batch, bucket_idx)
        else:
            from eole.inputters.audio_utils import tensorify_audio_training

            for bucket, bucket_idx in self._bucketing():
                indexed_bucket = [(ex, idx) for idx, ex in enumerate(bucket)]
                indexed_bucket.sort(key=lambda x: (x[0]["mel_length"], len(x[0]["tgt"]["tgt_ids"])))

                batches = list(self._audio_batch_iter(indexed_bucket, self.batch_size))

                if self.task == CorpusTask.TRAIN:
                    batches = self.random_shuffler(batches)

                for batch in batches:
                    tensor_batch = tensorify_audio_training(self.vocabs, batch, self.device)
                    yield (tensor_batch, bucket_idx)

    def _audio_batch_iter(self, data, batch_size):
        """Simple batching by sentence count for audio training."""
        minibatch = []
        for item in data:
            minibatch.append(item)
            if len(minibatch) >= batch_size:
                yield minibatch
                minibatch = []
        if minibatch:
            yield minibatch


class OnDeviceDatasetIter:
    def __init__(self, data_iter, device):
        self.data_iter = data_iter
        self.device = device

    def __iter__(self):
        for tensor_batch, bucket_idx in self.data_iter:
            for key in tensor_batch.keys():
                if key not in [
                    "cid",
                    "_bucket_cursor",
                    "ind_in_bucket",
                    "cid_line_number",
                    "left_pad",
                    "audio_file",
                    "src_type",
                ]:
                    if isinstance(tensor_batch[key], list):
                        tensor_batch[key] = [t.to(self.device) for t in tensor_batch[key]]
                    elif tensor_batch[key] is not None:
                        tensor_batch[key] = tensor_batch[key].to(self.device)
            yield (tensor_batch, bucket_idx)


def build_dynamic_dataset_iter(
    config,
    transforms,
    vocabs,
    task=CorpusTask.TRAIN,
    stride=1,
    offset=0,
    src=None,
    tgt=None,
    align=None,
    device_id=-1,
    model_type=None,
):
    """
    Build `DynamicDatasetIter` from opt.
    if src, tgt,align are passed then dataset is built from those lists
    instead of opt.[src, tgt, align]
    Typically this function is called for CorpusTask.[TRAIN,VALID,INFER]
    from the main train / predict scripts
    We disable automatic batching in the DataLoader.
    The custom optimized batching is performed by the
    custom class DynamicDatasetIter inherited from IterableDataset
    (and not by a custom collate function).
    We load opt.bucket_size examples, sort them and yield
    mini-batchs of size opt.batch_size.
    The bucket_size must be large enough to ensure homogeneous batches.
    Each worker will load opt.prefetch_factor mini-batches in
    advance to avoid the GPU waiting during the refilling of the bucket.
    """
    corpora = get_corpora(config, task, src=src, tgt=tgt, align=align)
    if corpora is None:
        assert task != CorpusTask.TRAIN, "only valid corpus is ignorable."
        return None
    device = get_device(device_id=device_id) if device_id >= 0 else torch.device("cpu")
    if hasattr(config, "training"):
        num_workers = getattr(config.training, "num_workers", 0)
    else:
        num_workers = 0
    indexed = task == CorpusTask.TRAIN and getattr(config.training, "indexed_dataset", False)
    if indexed:
        from eole.inputters.indexed import IndexedIterator

    if num_workers == 0 or task == CorpusTask.INFER:
        # single thread - create batch directly on GPU if device is gpu
        data_iter = DynamicDatasetIter.from_config(
            corpora,
            transforms,
            vocabs,
            config,
            task,
            stride=stride,
            offset=offset,
            device=device,
            model_type=model_type,
        )
        data_iter.num_workers = num_workers
        if indexed:
            return IndexedIterator(config, data_iter, data_iter)
        data_iter._init_datasets(0)  # when workers=0 init_fn not called
        return data_iter
    else:
        # multithread faster to create batch on CPU in each thread and then move it to gpu
        data_iter = DynamicDatasetIter.from_config(
            corpora,
            transforms,
            vocabs,
            config,
            task,
            stride=stride,
            offset=offset,
            device=torch.device("cpu"),
        )
        data_iter.num_workers = num_workers
        data_loader = DataLoader(
            data_iter,
            batch_size=None,
            # Recreating a loader must not advance the restored model RNG.
            generator=torch.Generator().manual_seed(config.seed) if indexed else None,
            pin_memory=True,
            multiprocessing_context="spawn",
            num_workers=data_iter.num_workers,
            worker_init_fn=data_iter._init_datasets,
            prefetch_factor=config.training.prefetch_factor,
        )
        # Move tensor_batch from cpu to device
        loader = OnDeviceDatasetIter(data_loader, device)
        return IndexedIterator(config, data_iter, loader) if indexed else loader
