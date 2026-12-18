"""Hashed n-gram lookup with a host-resident table and causal convolution."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from eole.modules.gated_residual import GroupedResidualNorm


class HostEmbeddingShard(nn.Module):
    """Keep mmap-backed checkpoint rows on CPU, including under module.to()."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.register_buffer("weight", torch.empty(0, width, device="cpu"))

    def _apply(self, fn, recurse=True):
        return self

    def load_checkpoint_tensor(self, name, tensor):
        if (
            name != "weight"
            or tensor.ndim != 2
            or tensor.shape[1] != self.width
            or not tensor.is_floating_point()
            or tensor.device.type != "cpu"
        ):
            raise ValueError(f"Invalid host embedding shard tensor: {name}")
        self.weight = tensor

    def forward(self, rows):
        weight = self.weight
        if weight.dtype == torch.float8_e4m3fn:
            return weight.view(torch.uint8).index_select(0, rows).view(weight.dtype).float()
        return weight.index_select(0, rows).float()


class NgramEmbedding(nn.Module):
    preserve_checkpoint_dtype = True

    def __init__(self, config, hidden_size, streams, eps):
        super().__init__()
        self.order = config.order
        self.eos_id = config.eos_id
        self.heads_per_order = config.heads_per_order
        self.hidden_size = hidden_size
        self.history = (config.conv_kernel_size - 1) * self.order
        heads = (self.order - 1) * self.heads_per_order
        if config.embedding_dim % heads:
            raise ValueError("N-gram embedding dimension must be divisible by the number of hash heads")
        head_dim = config.embedding_dim // heads
        self.table = nn.ModuleList(HostEmbeddingShard(head_dim) for _ in range(config.shards))
        self.register_buffer("table_scale", torch.ones(1))
        self.register_buffer("layer_multipliers", torch.zeros(self.order, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.zeros(heads, dtype=torch.long))
        self.register_buffer("ngram_heads_vocab_sizes", torch.ones(heads, dtype=torch.long))
        width = streams * hidden_size
        self.key_proj = nn.Linear(config.embedding_dim, width, bias=False)
        self.value_proj = nn.Linear(config.embedding_dim, hidden_size, bias=False)
        self.norm_key = GroupedResidualNorm(hidden_size, streams, eps)
        self.norm_query = GroupedResidualNorm(hidden_size, streams, eps)
        self.norm_conv = GroupedResidualNorm(hidden_size, streams, eps)
        self.conv1d = nn.Conv1d(width, width, config.conv_kernel_size, groups=width, dilation=self.order, bias=False)
        self.reset_cache()

    def _apply(self, fn, recurse=True):
        scale = self._buffers.pop("table_scale")
        try:
            super()._apply(fn, recurse=recurse)
            device = fn(scale.new_empty(0)).device
            scale = scale.to(device=device)
        finally:
            self._buffers["table_scale"] = scale
        return self

    def reset_cache(self):
        self.token_history = None
        self.conv_history = None

    def prepare_mapped_lookup(self, device):
        """Keep CUDA-addressable copies in host RAM and upload only shard descriptors."""
        weights = [shard.weight for shard in self.table]
        dtype = weights[0].dtype
        if any(not weight.size(0) or weight.dtype != dtype for weight in weights):
            raise ValueError("Mapped n-gram lookup requires nonempty shards with a common dtype")
        sizes = torch.tensor([0, *(weight.size(0) for weight in weights)], dtype=torch.long)
        offsets = self.ngram_heads_offsets.cpu()
        vocab_sizes = self.ngram_heads_vocab_sizes.cpu()
        if (offsets < 0).any() or (vocab_sizes <= 0).any() or (offsets + vocab_sizes > sizes.sum()).any():
            raise ValueError("Invalid n-gram head ranges for mapped host lookup")
        # These tensors own the GPU-visible addresses. The original weights continue
        # to serve prefill.
        pinned = [
            weight if weight.is_pinned() and weight.is_contiguous() else weight.contiguous().pin_memory()
            for weight in weights
        ]
        starts = sizes.cumsum(0).to(device)
        pointers = torch.tensor([weight.data_ptr() for weight in pinned], dtype=torch.long, device=device)
        self._mapped_weights = pinned
        self._mapped_starts = starts
        self._mapped_pointers = pointers
        return sum(weight.nbytes for weight in pinned)

    @property
    def has_mapped_lookup(self):
        return hasattr(self, "_mapped_pointers")

    def initialize_mapped_history(self, ids):
        if self.token_history is None:
            self.token_history = ids.new_full((1, self.order - 1), self.eos_id)

    def lookup_mapped(self, ids):
        from eole.triton.host_gather import gather_host_rows

        hashes = self._hash(ids, cached=True, fixed_history=True)
        rows = gather_host_rows(
            hashes,
            self._mapped_starts,
            self._mapped_pointers,
            width=self.table[0].width,
            dtype=self._mapped_weights[0].dtype,
        )
        return rows.float().reshape(*hashes.shape[:-1], -1) * self.table_scale

    def _lookup(self, mixed):
        """Gather host rows and scale them on the input device."""
        rows = self._lookup_hash(mixed.flatten().cpu(), pin_memory=mixed.is_cuda)
        rows = rows.to(mixed.device, non_blocking=mixed.is_cuda)
        return rows.reshape(*mixed.shape[:-1], -1) * self.table_scale.to(mixed.device)

    def _lookup_hash(self, flat, *, pin_memory=False):
        """Gather unscaled rows from the host table."""
        boundaries = getattr(self, "_host_boundaries", None)
        if boundaries is None:
            sizes = torch.tensor([shard.weight.size(0) for shard in self.table])
            if (sizes == 0).any():
                raise ValueError("The checkpoint is missing n-gram embedding shards")
            boundaries = self._host_boundaries = sizes.cumsum(0)
        shard_ids = torch.bucketize(flat, boundaries, right=True)
        if (flat < 0).any() or (shard_ids == len(self.table)).any():
            raise ValueError("N-gram index exceeds the checkpoint table")

        # Gather only touched mmap-backed shards. Give each CUDA transfer its
        # own pinned allocation so a later lookup cannot overwrite an in-flight copy.
        width = self.table[0].width
        output = torch.empty((flat.numel(), width), dtype=torch.float32, pin_memory=pin_memory)
        for index in shard_ids.unique().tolist():
            positions = (shard_ids == index).nonzero(as_tuple=True)[0]
            offset = int(boundaries[index - 1]) if index else 0
            output[positions] = self.table[index](flat[positions] - offset)
        return output

    def _hash(self, ids, cached, *, fixed_history=False):
        context = self.token_history if cached else None
        if context is None:
            context = ids.new_full((ids.shape[0], self.order - 1), self.eos_id)
        tokens = torch.cat((context, ids), dim=1)
        if fixed_history:
            self.token_history.copy_(tokens[:, 1 - self.order :])
        elif cached:
            self.token_history = tokens[:, 1 - self.order :].clone()
        mixed = ids * self.layer_multipliers[0]
        valid = torch.ones_like(ids, dtype=torch.bool)
        blocks = []
        for shift in range(1, self.order):
            previous = tokens[:, self.order - 1 - shift : -shift]
            valid = valid & (previous != self.eos_id)
            mixed = mixed ^ (torch.where(valid, previous, self.eos_id) * self.layer_multipliers[shift])
            head = slice((shift - 1) * self.heads_per_order, shift * self.heads_per_order)
            blocks.append(mixed.unsqueeze(-1) % self.ngram_heads_vocab_sizes[head] + self.ngram_heads_offsets[head])
        return torch.cat(blocks, dim=-1)

    def lookup(self, ids, cached):
        return self._lookup(self._hash(ids, cached))

    def forward(self, residual, ids, cached, *, staged_features=None):
        features = self.lookup(ids, cached) if staged_features is None else staged_features
        features = features.to(residual.dtype)
        keys = self.norm_key(self.key_proj(features)).unflatten(-1, (-1, self.hidden_size))
        queries = self.norm_query(residual).unflatten(-1, (-1, self.hidden_size))
        # Checkpoint definition: the raw key/query dot product is not
        # self-normalized the way a softmax gate would be, so the reference
        # applies scale * sign(s) * sqrt(|s|) before the sigmoid. clamp_min keeps
        # the gradient-free sqrt finite at zero.
        gate = (keys * queries).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.sign() * gate.abs().clamp_min(1e-6).sqrt()
        values = (gate.sigmoid() * self.value_proj(features).unsqueeze(-2)).flatten(-2)
        normed = self.norm_conv(values).transpose(1, 2)
        previous = self.conv_history if cached else None
        if previous is None:
            previous = normed.new_zeros((*normed.shape[:2], self.history))
        signal = torch.cat((previous, normed), dim=-1)
        if cached:
            history = signal[..., signal.shape[-1] - self.history :]
            if staged_features is None:
                self.conv_history = history.clone()
            else:
                self.conv_history.copy_(history)
        return values + F.silu(self.conv1d(signal)).transpose(1, 2)


class NgramStager:
    """Feed the host-resident ngram tables into a fixed-cache decode step.

    The tables stay in host memory, plain or CUDA-mapped, so every step has to
    move exactly the rows the next token reads. The stager owns the per-request
    split between the two lookup kinds, the device buffers the graph reads, and
    the single D2H/H2D pair that fills them.
    """

    def __init__(self, layers):
        self._layers = list(layers)
        self._mapped = []
        self._host = []
        self._staged = None
        self._mapped_ids = None

    @classmethod
    def for_decoder(cls, layers):
        """Build a stager for the layers that carry an ngram table, or None."""
        pairs = [
            (index, layer.ngram_embedding)
            for index, layer in enumerate(layers)
            if getattr(layer, "ngram_embedding", None) is not None
        ]
        return cls(pairs) if pairs else None

    def reset(self):
        self._mapped = []
        self._host = []
        self._staged = None
        self._mapped_ids = None

    def prepare(self, emb, ids):
        """One-time per-request setup: conv history, lookup split, staging buffers."""
        self._mapped = []
        self._host = []
        self._staged = {}
        for index, ngram in self._layers:
            if ngram.conv_history is None:
                ngram.conv_history = emb.new_zeros((1, ngram.conv1d.in_channels, ngram.history))
            if ngram.has_mapped_lookup and ngram._mapped_pointers.device == ids.device:
                ngram.initialize_mapped_history(ids)
                self._mapped.append((index, ngram))
            else:
                self._host.append((index, ngram))
        if self._mapped:
            self._mapped_ids = torch.empty_like(ids)

    def stage(self, emb, ids):
        """Prepare the request if needed, then stage this step's rows."""
        if self._staged is None:
            self.prepare(emb, ids)
        if self._mapped_ids is not None:
            self._mapped_ids.copy_(ids)
        for index, rows in self._host_rows(emb, ids):
            staged = self._staged.get(index)
            if staged is not None:
                staged.copy_(rows)
            else:
                self._staged[index] = rows

    def features(self, emb):
        """Per-layer features for this step; mapped tables are looked up on demand."""
        features = self._staged if self._staged is not None else {}
        if self._mapped_ids is None:
            return features
        features = dict(features)
        for index, ngram in self._mapped:
            features[index] = ngram.lookup_mapped(self._mapped_ids).to(emb.dtype)
        return features

    def _host_rows(self, emb, ids):
        """Gather this step's rows from the host tables, then upload them."""
        staging = self._host
        if not staging:
            return []
        if len(staging) == 1:
            index, ngram = staging[0]
            return [(index, ngram.lookup(ids, cached=True).to(emb.dtype))]
        # Several layers: one blocking index transfer, then one nonblocking row
        # transfer, instead of a sync per layer.
        hashes = [ngram._hash(ids, cached=True) for _, ngram in staging]
        flat = torch.cat([h.reshape(-1) for h in hashes]).cpu()
        gathered = []
        offset = 0
        for (_, ngram), h in zip(staging, hashes):
            count = h.numel()
            gathered.append(ngram._lookup_hash(flat[offset : offset + count]).flatten())
            offset += count
        joined = torch.empty(sum(rows.numel() for rows in gathered), dtype=torch.float32, pin_memory=emb.is_cuda)
        torch.cat(gathered, out=joined)
        device_rows = joined.to(emb.device, non_blocking=emb.is_cuda)
        return [
            (index, (rows.view(*h.shape[:-1], -1) * ngram.table_scale).to(emb.dtype))
            for (index, ngram), h, rows in zip(staging, hashes, device_rows.split([g.numel() for g in gathered]))
        ]
