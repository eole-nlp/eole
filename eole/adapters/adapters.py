"""Vision adapters for multimodal models."""

import math
import torch
import torch.nn as nn

from eole.constants import LayerNorm


class BaseVisionAdapter(nn.Module):
    """
    Base class for all vision-to-language adapters.

    Adapters take visual token embeddings produced by a vision encoder and
    transform them into a sequence of embeddings consumable by a language
    model decoder.

    All subclasses must implement:
        forward(x, image_sizes)

    Expected input format:
        x: Tensor of shape (B, N, D) or (1, sum_i N_i, D)
        image_sizes: Tensor of shape (B, 2), containing (height_px, width_px)
                     for each image in the batch.
    """

    def forward(self, x, image_sizes=None):
        raise NotImplementedError


def compute_patch_grid(image_sizes, patch_size):
    """
    Compute patch grid dimensions for each image.

    Args:
        image_sizes: Iterable of (height_px, width_px).
        patch_size: Size of one vision patch in pixels.

    Returns:
        List of (height_in_patches, width_in_patches).
    """
    grids = []
    for h, w in image_sizes:
        if h % patch_size != 0 or w % patch_size != 0:
            raise ValueError(f"Image size ({h}, {w}) not divisible by patch_size {patch_size}")
        grids.append((h // patch_size, w // patch_size))
    return grids


def split_by_image(x, image_sizes, patch_size):
    """
    Split a concatenated patch sequence into per-image tensors.

    Args:
        x: Tensor of shape (sum_i N_i, D).
        image_sizes: Tensor of shape (B, 2).
        patch_size: Vision patch size in pixels.

    Returns:
        xs: Tuple of tensors, one per image.
        grids: List of (height, width) patch grids.
    """
    grids = compute_patch_grid(image_sizes, patch_size)
    counts = [h * w for h, w in grids]
    return x.split(counts), grids


class LinearPatchMerger(nn.Module):
    """
    Spatial patch merger using learned linear projection.

    This module merges non-overlapping spatial blocks of size
    (spatial_merge_size x spatial_merge_size) from a vision encoder's
    patch grid into a single token.

    The merging is performed per image, but the final linear projection
    is applied once globally, matching the behavior of the original
    PatchMerger implementation.

    Input:
        image_features: Tensor of shape (1, sum_i N_i, D)
            Concatenated patch embeddings for a batch of images.

        image_sizes: Tensor of shape (B, 2)
            Image sizes in pixels as (height, width).

    Output:
        Tensor of shape (1, sum_i (N_i / spatial_merge_size^2), D)
    """

    def __init__(self, hidden_size, patch_size, spatial_merge_size):
        """
        Args:
            hidden_size: Dimensionality of vision encoder embeddings (D).
            patch_size: Size of a single vision patch in pixels.
            spatial_merge_size: Number of patches to merge per spatial dimension.
        """
        super().__init__()
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.merging_layer = nn.Linear(
            hidden_size * spatial_merge_size**2,
            hidden_size,
            bias=False,
        )

    def forward(self, image_features: torch.Tensor, image_sizes: torch.Tensor):
        """
        Merge spatial patches into larger visual tokens.

        Args:
            image_features: (1, sum_i N_i, D)
            image_sizes: (B, 2), image sizes in pixels

        Returns:
            Tensor of shape (1, sum_i L_i, D), where
            L_i = (H_i / S) * (W_i / S)
        """
        D = image_features.shape[-1]
        xs, grids = split_by_image(image_features.squeeze(0), image_sizes, self.patch_size)

        outputs = []
        for xi, (h, w) in zip(xs, grids):
            # (N_i, D) → (1, D, h, w)
            xi = xi.view(h, w, D).permute(2, 0, 1).unsqueeze(0)

            # unfold → (1, D*S*S, L)
            xi = torch.nn.functional.unfold(
                xi,
                kernel_size=self.spatial_merge_size,
                stride=self.spatial_merge_size,
            )

            # (L, D*S*S)
            xi = xi.view(D * self.spatial_merge_size**2, -1).t()
            outputs.append(xi)

        # Concatenate all images on token axis
        merged = torch.cat(outputs, dim=0)  # (sum L_i, D*S*S)

        # Single projection, identical to original
        merged = self.merging_layer(merged).unsqueeze(0)  # (1, sum L_i, D)
        return merged


class VisionLanguageAdapter(BaseVisionAdapter):
    """
    Generic vision-language adapter used by LLaVA-style architectures.

    This adapter optionally performs spatial patch merging followed by
    a two-layer MLP projection into the decoder embedding space.

    When spatial merging is disabled, the adapter reduces to a simple
    MLP projector.
    """

    def __init__(self, model_config, running_config=None):
        """
        Args:
            model_config: Model configuration object containing encoder and
                          decoder parameters.
            running_config: Optional runtime configuration (unused).
        """
        super().__init__()
        enc, dec = model_config.encoder, model_config.decoder
        self.has_patch = model_config.spatial_merge_size > 1

        if self.has_patch:
            self.layernorm = LayerNorm[enc.layer_norm](enc.hidden_size, eps=1e-5)
            self.patch_merger = LinearPatchMerger(
                enc.hidden_size,
                enc.patch_size,
                model_config.spatial_merge_size,
            )
        bias = getattr(model_config, "adapter_bias", False)
        self.w_in = nn.Linear(enc.hidden_size, dec.hidden_size, bias=bias)
        self.gelu = nn.GELU()
        self.w_out = nn.Linear(dec.hidden_size, dec.hidden_size, bias=bias)

    def forward(self, x, image_sizes=None):
        """
        Args:
            x: Vision encoder outputs of shape (1, N, D).
            image_sizes: Tensor of shape (B, 2) containing image sizes.

        Returns:
            Projected visual tokens of shape (1, M, decoder_hidden_size).
        """
        if self.has_patch:
            x = self.layernorm(x)
            x = self.patch_merger(x, image_sizes)
        return self.w_out(self.gelu(self.w_in(x)))


class Gemma3MultiModalProjector(BaseVisionAdapter):
    """
    Multi-modal projector used in Gemma 3 models.

    This projector downsamples the vision encoder patch grid using
    average pooling to a fixed number of tokens per image, followed by
    RMS normalization and linear projection.
    """

    def __init__(self, model_config, running_config=None):
        """
        Args:
            model_config: Model configuration containing encoder and decoder
                          parameters, including mm_tokens_per_image.
            running_config: Optional runtime configuration (unused).
        """
        super().__init__()
        in_dim = model_config.encoder.hidden_size
        out_dim = model_config.decoder.hidden_size
        image_size = model_config.encoder.image_size
        patch_size = model_config.encoder.patch_size
        mm_tokens = model_config.encoder.mm_tokens_per_image

        self.w_in = nn.Linear(in_dim, out_dim, bias=False)
        self.norm = LayerNorm["gemma-rms"](in_dim)  # forced because no value in config file

        patches = image_size // patch_size
        tokens_side = int(mm_tokens**0.5)
        kernel = patches // tokens_side
        self.pool = nn.AvgPool2d(kernel, stride=kernel)

    def forward(self, x, image_sizes=None):
        """
        Args:
            x: Vision encoder output of shape (B, N, D), where N is assumed
               to form a square grid.
            image_sizes: Unused (kept for interface compatibility).

        Returns:
            Tensor of shape (B, mm_tokens_per_image, decoder_hidden_size).
        """
        b, n, d = x.shape
        h = int(n**0.5)
        x = x.transpose(1, 2).view(b, d, h, h)
        x = self.pool(x).flatten(2).transpose(1, 2).contiguous()
        return self.w_in(self.norm(x)).type_as(x)


class Gemma4MultiModalProjector(BaseVisionAdapter):
    """
    Multi-modal projector used in Gemma 4 models.

    Downsamples the vision encoder patch grid using average pooling with a
    fixed kernel size (pooling_kernel_size, typically 3 for Gemma4), then
    scales by sqrt(hidden_size) (matching Gemma4VisionPooler), followed by
    RMS normalization (no learnable scale, matching Gemma4MultimodalEmbedder)
    and a linear projection.
    Unlike Gemma3MultiModalProjector this uses pooling_kernel_size directly
    from the config instead of deriving it from image_size, supporting
    variable-resolution inputs.
    """

    def __init__(self, model_config, running_config=None):
        super().__init__()
        from eole.modules.attention.rmsnorm import RMSNormNoScale

        in_dim = model_config.encoder.hidden_size
        out_dim = model_config.decoder.hidden_size
        kernel = model_config.encoder.pooling_kernel_size
        # patch_size needed for exact patch-grid recovery from pixel dimensions
        self.patch_size = model_config.encoder.patch_size or 16
        self.pool_kernel_size = kernel

        self.w_in = nn.Linear(in_dim, out_dim, bias=False)
        # HF Gemma4MultimodalEmbedder uses Gemma4RMSNorm(with_scale=False):
        # plain RMS normalisation with no learnable scale weight.
        self.norm = RMSNormNoScale(in_dim)
        self.pool = nn.AvgPool2d(kernel, stride=kernel)
        self.root_hidden_size = math.sqrt(in_dim)

        # Gemma4: optional output standardization (std_bias/std_scale).
        # HF applies this after the pooler, before norm + linear projection.
        if getattr(model_config.encoder, "standardize", False):
            self.register_buffer("std_bias", torch.zeros(in_dim))
            self.register_buffer("std_scale", torch.ones(in_dim))
        else:
            self.std_bias = None
            self.std_scale = None

    def forward(self, x, image_sizes=None):
        """
        Args:
            x: Vision encoder output of shape (1, sum_i N_i, D) for packed
               multi-image inputs, or (B, N, D) for uniform single images.
               The encoder concatenates all images into a single sequence
               dimension (batch=1), so we must split by image_sizes.
            image_sizes: Tensor of shape (B, 2) with (H_px, W_px) per image.

        Returns:
            Tensor of shape (B, tokens_after_pool, decoder_hidden_size).
        """
        _, _, d = x.shape

        def _pool_single_image(img_seq: torch.Tensor, h_p: int, w_p: int) -> torch.Tensor:
            if h_p <= 0 or w_p <= 0:
                raise ValueError(f"Patch grid dimensions must be positive, got ({h_p}, {w_p})")
            if h_p % self.pool_kernel_size != 0 or w_p % self.pool_kernel_size != 0:
                raise ValueError(f"Patch grid ({h_p}, {w_p}) not divisible by pooling kernel {self.pool_kernel_size}")
            # (N, D) -> (1, D, H, W) -> pool -> (1, pooled_tokens, D)
            xi = img_seq.transpose(0, 1).reshape(1, d, h_p, w_p)
            return self.pool(xi).flatten(2).transpose(1, 2)

        if image_sizes is not None and len(image_sizes) > 0:
            grids = compute_patch_grid(image_sizes.tolist(), self.patch_size)
            counts = [h_p * w_p for h_p, w_p in grids]

            pooled_parts = []
            if x.size(0) == 1:
                # Packed: x = (1, sum_i N_i, D)
                if sum(counts) != x.size(1):
                    raise ValueError(
                        f"Packed vision sequence length mismatch: got {x.size(1)}; "
                        f"expected {sum(counts)} (sum of {counts}) from image_sizes"
                    )
                seq = x.squeeze(0)
                start = 0
                for (h_p, w_p), n_i in zip(grids, counts):
                    img_seq = seq[start : start + n_i]
                    start += n_i
                    pooled_parts.append(_pool_single_image(img_seq, h_p, w_p))
            elif x.size(0) == len(grids):
                # Non-packed: x = (B, N_i, D) with one image per batch row
                for i, ((h_p, w_p), n_i) in enumerate(zip(grids, counts)):
                    if x.size(1) != n_i:
                        raise ValueError(
                            f"Non-packed sequence length mismatch at image {i}: got {x.size(1)}, expected {n_i}"
                        )
                    pooled_parts.append(_pool_single_image(x[i], h_p, w_p))
            else:
                raise ValueError(f"Unexpected vision tensor shape {tuple(x.shape)} for {len(grids)} images")

            pooled = torch.cat(pooled_parts, dim=0)
        else:
            # No image_sizes: fall back to square grids with validation.
            b, n, d_in = x.shape
            h_p = int(n**0.5)
            if h_p * h_p != n:
                raise ValueError(
                    f"Cannot infer square patch grid: sequence length {n} is not a perfect square. "
                    f"provide image_sizes for non-square grids"
                )
            if h_p % self.pool_kernel_size != 0:
                raise ValueError(
                    f"Inferred patch grid ({h_p}, {h_p}) not divisible by pooling kernel {self.pool_kernel_size}"
                )
            xi = x.transpose(1, 2).reshape(b, d_in, h_p, h_p)
            pooled = self.pool(xi).flatten(2).transpose(1, 2)
        # Scale by sqrt(hidden_size) to match HF Gemma4VisionPooler behaviour.
        pooled = pooled * self.root_hidden_size
        # Gemma4: optional standardization after pooler, matching HF order.
        if self.std_bias is not None:
            pooled = (pooled - self.std_bias) * self.std_scale
        # Apply RMS norm + linear projection.
        return self.w_in(self.norm(pooled)).type_as(pooled)


class DeepSeekOCRProjector(BaseVisionAdapter):
    """
    Projector used in DeepSeek OCR models.

    Expects concatenated visual features (e.g., multi-branch encoder
    outputs) and applies a single linear projection to decoder space.
    """

    def __init__(self, model_config, running_config=None):
        """
        Args:
            model_config: Model configuration object.
            running_config: Optional runtime configuration (unused).
        """
        super().__init__()
        self.w_in = nn.Linear(
            model_config.encoder.hidden_size * 2,
            model_config.decoder.hidden_size,
            bias=getattr(model_config, "adapter_bias", False),
        )

    def forward(self, x, image_sizes=None):
        """
        Args:
            x: Tensor of shape (..., 2 * encoder_hidden_size).
            image_sizes: Unused.

        Returns:
            Tensor projected to decoder hidden size.
        """
        return self.w_in(x)


class SpatialMergeProjector(BaseVisionAdapter):
    """Drop each class token, merge spatial neighbors, then project to the text width."""

    def __init__(self, model_config, running_config=None):
        super().__init__()
        encoder = model_config.encoder
        self.patch_size = encoder.patch_size
        self.merge = model_config.spatial_merge_size
        self.linear_1 = nn.Linear(encoder.hidden_size * self.merge**2, encoder.projector_hidden_size, bias=False)
        self.linear_2 = nn.Linear(encoder.projector_hidden_size, model_config.decoder.hidden_size, bias=False)

    def forward(self, x, image_sizes):
        grids = compute_patch_grid(image_sizes, self.patch_size)
        merge = self.merge
        for h, w in grids:
            if h % merge or w % merge:
                raise ValueError(
                    f"SpatialMergeProjector needs a patch grid divisible by spatial_merge_size=" f"{merge}, got {h}x{w}"
                )
        patches = x.squeeze(0).split([h * w + 1 for h, w in grids])
        merged = [
            tokens[1:]
            .reshape(h // merge, merge, w // merge, merge, -1)
            .permute(0, 2, 1, 3, 4)
            .reshape(h * w // merge**2, -1)
            for tokens, (h, w) in zip(patches, grids)
        ]
        return self.linear_2(torch.nn.functional.gelu(self.linear_1(torch.cat(merged)))).unsqueeze(0)


class Qwen3_5VisionMerger(BaseVisionAdapter):
    """
    Vision-to-language adapter for Qwen3.5 VL (and Qwen3 VL) models.

    Replicates ``Qwen3_5VisionPatchMerger``:

    1. Apply LayerNorm to each patch token independently.
    2. Group spatially adjacent ``spatial_merge_size × spatial_merge_size`` patches
       together using ``torch.nn.functional.unfold`` (handles arbitrary image grids).
    3. Project through ``linear_fc1`` (with GELU) then ``linear_fc2``.

    The adapter weight names mirror the HuggingFace checkpoint:

    * ``adapter.norm.*``          ← ``visual.merger.norm.*``
    * ``adapter.linear_fc1.*``   ← ``visual.merger.linear_fc1.*``
    * ``adapter.linear_fc2.*``   ← ``visual.merger.linear_fc2.*``
    """

    def __init__(self, model_config, running_config=None):
        super().__init__()
        enc = model_config.encoder
        dec_hidden_size = model_config.decoder.hidden_size
        hidden_size = enc.hidden_size
        self.patch_size = enc.patch_size
        self.spatial_merge_size = model_config.spatial_merge_size
        merged_size = hidden_size * (self.spatial_merge_size**2)

        self.norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(merged_size, merged_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(merged_size, dec_hidden_size)

    def forward(self, x, image_sizes=None):
        """
        Args:
            x: Vision encoder outputs of shape (1, total_patches, hidden_size).
            image_sizes: Tensor of shape (B, 2) with image sizes in pixels.

        Returns:
            Tensor of shape (1, total_merged_tokens, decoder_hidden_size).
        """
        D = x.shape[-1]
        # Apply LayerNorm per token before spatial merging
        x = self.norm(x.squeeze(0))  # (total_patches, hidden_size)

        if image_sizes is not None:
            # Split by image, spatially merge, then concatenate
            xs, grids = split_by_image(x, image_sizes, self.patch_size)
            m = self.spatial_merge_size
            outputs = []
            for xi, (h, w) in zip(xs, grids):
                # xi: (h*w, D) → (1, D, h, w) for unfold
                xi = xi.view(h, w, D).permute(2, 0, 1).unsqueeze(0)
                # Unfold: (1, D*S*S, merged_h*merged_w)
                xi = torch.nn.functional.unfold(
                    xi,
                    kernel_size=m,
                    stride=m,
                )
                # Transpose: (merged_h*merged_w, D*S*S) — unfold produces
                # channel-first layout (D outermost, then kernel positions).
                xi = xi.view(D * m**2, -1).t()
                # Rearrange from (D, m²) to (m², D) spatial-first layout so
                # that each merged-block row matches HF's block-interleaved
                # concatenation order: [patch0[0:D], patch1[0:D], ..., patchM[0:D]]
                xi = xi.view(-1, D, m * m).transpose(1, 2).reshape(-1, D * m * m)
                outputs.append(xi)
            merged = torch.cat(outputs, dim=0)
        else:
            # No image_sizes: assume patches are already in spatial-merge-block order
            merged = x.view(-1, D * self.spatial_merge_size**2)

        # Project through FC layers
        merged = self.linear_fc2(self.act_fn(self.linear_fc1(merged)))
        return merged.unsqueeze(0)  # (1, total_merged_tokens, dec_hidden_size)


class HunYuanVisionPatchMerger(BaseVisionAdapter):
    """
    Vision adapter used by HunYuan-style multimodal models.

    This adapter:
    - processes each image independently
    - applies convolutional spatial merging
    - injects special image tokens (begin, end, newline)
    - projects features into the decoder embedding space
    """

    def __init__(self, model_config, running_config=None):
        """
        Args:
            model_config: Model configuration containing encoder, decoder,
                          and spatial merge parameters.
            running_config: Optional runtime configuration (unused).
        """
        super().__init__()

        enc, dec = model_config.encoder, model_config.decoder
        self.patch_size = enc.patch_size
        spatial_merge_size = model_config.spatial_merge_size
        rms_norm_eps = getattr(model_config.encoder, "norm_eps", 1e-5)

        scale = dec.hidden_size**-0.5

        self.proj = nn.Sequential(
            nn.Conv2d(
                enc.hidden_size,
                enc.hidden_size * 2,
                kernel_size=spatial_merge_size,
                stride=spatial_merge_size,
            ),
            nn.GELU(),
            nn.Conv2d(enc.hidden_size * 2, enc.hidden_size * 4, kernel_size=1),
        )
        self.mlp = nn.Linear(enc.hidden_size * 4, dec.hidden_size)

        self.image_newline = nn.Parameter(torch.randn(enc.hidden_size * 4) * scale)
        self.image_begin = nn.Parameter(torch.randn(dec.hidden_size) * scale)
        self.image_end = nn.Parameter(torch.randn(dec.hidden_size) * scale)
        self.image_sep = nn.Parameter(torch.randn(dec.hidden_size) * scale)

        self.before_rms = LayerNorm["rms"](enc.hidden_size, eps=rms_norm_eps)
        self.after_rms = LayerNorm["rms"](dec.hidden_size, eps=rms_norm_eps)

    def forward(self, x, image_sizes):
        """
        Args:
            x: Tensor of shape (1, sum_i N_i, encoder_hidden_size).
            image_sizes: Tensor of shape (B, 2) with image sizes in pixels.

        Returns:
            Tensor of shape (1, sum_i L_i, decoder_hidden_size), where each
            image contributes its own begin/end tokens.
        """
        x = x.squeeze(0)
        xs, grids = split_by_image(x, image_sizes, self.patch_size)
        outputs = []

        for xi, (h, w) in zip(xs, grids):
            xi = self.before_rms(xi)
            xi = xi.view(h, w, -1).permute(2, 0, 1).unsqueeze(0)
            xi = self.proj(xi)

            newline = self.image_newline.view(1, -1, 1, 1)
            xi = torch.cat([xi, newline.expand(1, -1, xi.shape[2], 1)], dim=-1)

            xi = xi.flatten(2).transpose(1, 2)
            xi = self.mlp(xi)

            xi = torch.cat([self.image_begin[None, None, :], xi, self.image_end[None, None, :]], dim=1)

            outputs.append(self.after_rms(xi).squeeze(0))

        return torch.cat(outputs, dim=0).unsqueeze(0)
