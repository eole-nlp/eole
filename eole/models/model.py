import torch
import torch.nn as nn
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Optional, Union
import os
from safetensors.torch import load_file

from eole.utils.logging import logger

# might not be useful after full refactor
from eole.modules.mlp.lora import (
    replace_lora_linear,
    replace_lora_embedding,
    mark_only_lora_as_trainable,
)
from torch.nn.utils import skip_init
from torch.nn.init import xavier_uniform_, zeros_, uniform_, normal_
from eole.utils.device import get_device
from eole.utils.misc import sequence_mask
from eole.data.vocab_io import dict_to_vocabs
from eole.config.inference import InferenceConfig

# copied from model_builder to facilitate tests, but should not live there in the end
from eole.encoders import str2enc
from eole.decoders import str2dec
from eole.adapters import str2adapter
from eole.constants import DefaultTokens, LayerNormFP32, TORCH_DTYPES
from eole.modules.quant.vocabulary_quantization import apply_logit_softcap
from eole.modules.mlp.embeddings import Embeddings, RobertaEmbeddings
from eole.models.checkpoint_io import CheckpointLoader, load_safetensors_shards
from eole.models.model_saver import get_metadata
from eole.modules.alignment.heads import AudioAlignmentHead
from eole.modules.mlp.estimator import FeedForward
from eole.modules.mlp.representation import LayerwiseAttention, RepresentationExtractor

from eole.modules.speculation.mtp import MTPHead

from eole.encoders.vision import VisionEncoder
from eole.encoders.encoder import AudioEncoderBase


@dataclass
class ModelOutput:
    """Structured output from model forward pass.

    Replaces the raw tuple ``(dec_out, attns, estim)`` with a named
    dataclass while remaining backward-compatible via tuple unpacking.

    Attributes:
        dec_out: Decoder output tensor ``(batch, tgt_len, hidden)``
            (or encoder output for encoder-only models).
        attns: Attention weight dict ``{attn_type: (batch, head, tgt_len, src_len)}``
            for encoder-decoder/decoder models, or encoder final hidden
            state(s) (tensor, or tuple thereof for RNNs) for encoder-only
            models, or None.
        estim: Estimator output (scalar per sample), or None if estimator is disabled.
        mtp_outputs: List of MTP head outputs ``(batch, seq_len, hidden)`` for each
            auxiliary head, or None when MTP is disabled / during inference.
    """

    dec_out: torch.Tensor
    # attns can be: an attention-weight dict (encoder-decoder/decoder models),
    # a single tensor of encoder final hidden states, or a tuple of such
    # tensors for RNN encoders (h_n, c_n), or None (some encoder-only models).
    attns: Optional[Union[Dict[str, Any], torch.Tensor, tuple]] = None
    estim: Optional[torch.Tensor] = None
    mtp_outputs: Optional[list] = None

    def __iter__(self):
        """Allow tuple unpacking: ``dec_out, attns, estim = model(...)``."""
        return iter((self.dec_out, self.attns, self.estim))

    def __getitem__(self, idx):
        """Allow indexing: ``model_output[0]`` for dec_out."""
        return (self.dec_out, self.attns, self.estim)[idx]

    def __len__(self):
        return 3


def build_encoder(model_config, running_config=None):
    """
    Various encoder dispatcher function.
    Args:
        opt: the option in current environment.
    """
    enc_type = model_config.encoder.encoder_type
    return str2enc[enc_type](model_config.encoder, running_config=running_config)


def build_adapter(model_config, running_config=None):
    """
    Various adapter dispatcher function.
    """
    adapter_type = model_config.adapter
    return str2adapter[adapter_type](model_config, running_config=running_config)


def build_decoder(model_config, running_config=None):
    """
    Various decoder dispatcher function.
    Args:
        opt: the option in current environment.
    """
    dec_type = (
        "ifrnn"
        if model_config.decoder.decoder_type == "rnn" and model_config.input_feed
        else model_config.decoder.decoder_type
    )
    return str2dec[dec_type](
        model_config.decoder,
        running_config=running_config,
    )


def build_src_emb(model_config, vocabs, running_config=None):
    # Build embeddings.
    pad_token = vocabs["specials"].get("pad_token", DefaultTokens.PAD)
    src_pad_idx = vocabs["src"][pad_token]
    if getattr(model_config.embeddings, "embedding_type", "standard") == "roberta":
        src_emb = RobertaEmbeddings(
            word_vec_size=model_config.embeddings.src_word_vec_size,
            word_padding_idx=src_pad_idx,
            word_vocab_size=len(vocabs["src"]),
            dropout=getattr(running_config, "dropout", [0.0])[0],
            n_positions=model_config.embeddings.n_positions,
            token_type_vocab_size=max(1, getattr(model_config.embeddings, "token_type_vocab_size", 0)),
            embedding_layer_norm=getattr(model_config.embeddings, "embedding_layer_norm", False),
            norm_eps=model_config.norm_eps,
        )
    else:
        src_emb = Embeddings(
            word_vec_size=model_config.embeddings.src_word_vec_size,
            position_encoding_type=model_config.embeddings.position_encoding_type,
            position_shift=model_config.embeddings.position_shift,
            dropout=getattr(running_config, "dropout", [0.0])[0],
            word_padding_idx=src_pad_idx,
            word_vocab_size=len(vocabs["src"]),
            sparse=getattr(running_config, "optim", None) == "sparseadam",
            freeze_word_vecs=model_config.embeddings.freeze_word_vecs_enc,
            n_positions=model_config.embeddings.n_positions,
            normalize=model_config.embeddings.normalize,
        )
    return src_emb


def build_scorer_inference_config(model_dir, compute_dtype):
    config = InferenceConfig(model_path=model_dir, compute_dtype=compute_dtype, estim_only=True, with_score=True)
    config.check_self_attn_backend()
    return config


def build_tgt_emb(model_config, vocabs, running_config=None, share_embeddings=False, src_emb=None):
    # Build embeddings.
    pad_token = vocabs["specials"].get("pad_token", DefaultTokens.PAD)
    tgt_emb = Embeddings(
        word_vec_size=model_config.embeddings.tgt_word_vec_size,
        position_encoding_type=model_config.embeddings.position_encoding_type,
        position_shift=model_config.embeddings.position_shift,
        dropout=getattr(running_config, "dropout", [0.0])[0],
        word_padding_idx=vocabs["tgt"][pad_token],
        word_vocab_size=len(vocabs["tgt"]),
        sparse=getattr(running_config, "optim", None) == "sparseadam",
        freeze_word_vecs=model_config.embeddings.freeze_word_vecs_dec,
        n_positions=model_config.embeddings.n_positions,
        normalize=model_config.embeddings.normalize,
    )

    if share_embeddings:
        tgt_emb.embeddings.weight = src_emb.embeddings.weight  # not sure if we need pe.weight too

    return tgt_emb


class BaseModel(nn.Module):
    """Core trainable object. Implements a trainable interface
    for a simple, generic encoder / decoder or decoder only model.

    Args:
      encoder (eole.encoders.EncoderBase): an encoder object
      decoder (eole.decoders.DecoderBase): a decoder object"""

    #: Whether ``forward()`` is decoder-only, i.e. it decodes its first
    #: positional argument and ignores the second (cf. ``DecoderModel``).
    #: Used by :meth:`compute_log_probs` to route ``tgt`` correctly.
    is_decoder_only = False

    def __init__(self, **kwargs):
        super(BaseModel, self).__init__()
        self.encoder = kwargs.get("encoder", None)
        self.adapter = kwargs.get("adapter", None)
        self.decoder = kwargs.get("decoder", None)
        self.src_emb = kwargs.get("src_emb", None)
        self.tgt_emb = kwargs.get("tgt_emb", None)
        self.add_estimator = kwargs.get("add_estimator", False)
        self.estimator_type = kwargs.get("estimator_type", "average")
        self.hidden_size = kwargs.get("hidden_size", None)
        self.share_decoder_embeddings = False
        if (
            self.encoder is not None
            and self.src_emb is None
            and not isinstance(self.encoder, (VisionEncoder, AudioEncoderBase))
        ):
            raise ValueError("An Encoder needs source Embeddings")
        if self.decoder is not None and self.tgt_emb is None:
            raise ValueError("A Decoder needs target Embeddings")
        if self.encoder is None and self.decoder is None:
            raise ValueError("A Model need an Encoder or a Decoder")

    @classmethod
    def build_blocks(cls, model_config, vocabs, running_config=None):
        """Where the blocks (encoder/decoder/etc) are actually instantiated,
        depending on the actual subclass."""
        # TODO we might want to put the share_embeddings assert here (previous model_builder L228)
        raise NotImplementedError

    def _setup_device_and_offset(self, running_config, device_id=None):
        """Determine device and offset for tensor parallel or single device setup."""
        device = get_device(device_id=device_id)
        if running_config.world_size > 1 and running_config.parallel_mode == "tensor_parallel":
            tp_offset = running_config.gpu_ranks[device_id] if device_id is not None else 0
        else:
            tp_offset = 0
        return device, tp_offset

    def _apply_freezing(self, running_config):
        """Apply encoder/decoder freezing based on config."""
        if running_config.freeze_encoder:
            self.encoder.requires_grad_(False)
            if getattr(self, "adapter", None) is not None:
                self.adapter.requires_grad_(False)

        if running_config.freeze_decoder:
            self.decoder.requires_grad_(False)
            self.generator.requires_grad_(False)
            if getattr(self, "mtp_heads", None) is not None:
                self.mtp_heads.requires_grad_(False)

    def _initialize_weights_and_embeddings(self, running_config):
        """Initialize model weights and load pretrained embeddings."""
        self.init_weights(running_config)

        if hasattr(self, "encoder") and hasattr(self.encoder, "embeddings"):
            self.src_emb.load_pretrained_vectors(running_config.pre_word_vecs_enc)
        if hasattr(self.decoder, "embeddings"):
            self.tgt_emb.load_pretrained_vectors(running_config.pre_word_vecs_dec)

    def _prepare_for_inference(self, running_config):
        """Apply inference-specific transformations."""
        if running_config.compute_dtype == torch.int8:
            torch.quantization.quantize_dynamic(self, dtype=torch.qint8, inplace=True)

        if getattr(running_config, "quant_type", "") == "autoround":
            from eole.config.inference import resolve_auto_flag
            from eole.modules.quant.autoround_linear import post_init_autoround_linear

            # Deferral must follow the same auto resolution as the fusion pass,
            # which runs later and keys off the decoder's fixed-cache graph.
            extended_graph = getattr(getattr(self, "decoder", None), "extended_decode_cuda_graph", False)
            post_init_autoround_linear(
                self,
                defer_kvq=resolve_auto_flag(getattr(running_config, "fuse_kvq", None), auto=extended_graph),
                defer_gate=resolve_auto_flag(getattr(running_config, "fuse_gate", None), auto=extended_graph),
            )

        self.eval()
        decoder = getattr(self, "decoder", None)
        if getattr(decoder, "layer_schedule", None) is not None:
            decoder.prepare_looped_inference(running_config)
        elif getattr(running_config, "block_float_expert_backend", "weight_only") == "native_fp4":
            raise ValueError("native_fp4 expert execution currently requires a compatible looped model")
        for name, module in self.named_modules():
            if hasattr(module, "dropout_p"):
                module.dropout_p = 0.0

    def _prepare_for_training(self, running_config, vocabs, metadata, device, tp_offset):
        """Apply training-specific setup."""
        should_load = metadata is not None
        should_init = metadata is None or getattr(running_config, "update_vocab", False)

        if should_init:
            self._initialize_weights_and_embeddings(running_config)

        if should_load:
            strict = not getattr(running_config, "update_vocab", False)
            CheckpointLoader(self, running_config=running_config, vocabs=vocabs, metadata=metadata).load(
                running_config.get_model_path(), device=device, tp_offset=tp_offset, strict=strict
            )
        else:
            self.to(running_config.storage_dtype)
            self.to(device)

        # Ensure LayerNormFP32 stays in float32
        for name, module in self.named_modules():
            if isinstance(module, LayerNormFP32):
                module.to(torch.float32)

        self._apply_freezing(running_config)

    @classmethod
    def build(cls, model_config, vocabs, running_config):
        """Build a complete model with all components."""
        logger.info("Building model...")

        # Build core blocks
        model = cls.build_blocks(model_config, vocabs, running_config=running_config)
        model.share_decoder_embeddings = model_config.share_decoder_embeddings

        # Build generator if needed
        if model_config.decoder is not None:
            model.build_generator(model_config, running_config, vocabs)
        else:
            model.generator = None

        # Apply quantization and LoRA
        model.maybe_quantize(running_config)
        model.maybe_lora(running_config)
        # Quantization and LoRA can replace the generator completely.
        if model.generator is not None:
            apply_logit_softcap(model.generator, getattr(model_config.decoder, "final_logit_softcap", None))

        return model

    @classmethod
    def for_training(cls, model_config, vocabs, running_config, metadata=None, device_id=0):
        """Create and configure a model for training.

        Args:
            model_config: Model architecture configuration
            vocabs: Source and target vocabularies
            running_config: Training configuration
            metadata: Optional checkpoint metadata
            device_id: Device ID for multi-GPU setup

        Returns:
            Configured model ready for training
        """
        # Build model
        model = cls.build(model_config, vocabs, running_config)

        # Setup device
        device, tp_offset = model._setup_device_and_offset(running_config, device_id)

        # Prepare for training
        model._prepare_for_training(running_config, vocabs, metadata, device, tp_offset)

        logger.info(model)
        return model

    @classmethod
    def for_inference(cls, running_config, device_id=0, model_path=None):
        """Create and configure a model for inference.

        Args:
            running_config: Inference configuration (PredictConfig)
            device_id: Device ID for inference
            model_path: Optional path to model checkpoint

        Returns:
            tuple: (model, vocabs, model_config)
        """
        # Load metadata and setup
        if model_path is None:
            model_path = running_config.model_path[0]

        metadata = get_metadata(model_path)
        model_config = metadata["config"].model

        # Merge inference config with checkpoint config
        update_dict = {"model": model_config}
        if "quant_type" not in running_config.model_fields_set:
            update_dict["quant_type"] = metadata["config"].training.quant_type
        if "quant_layers" not in running_config.model_fields_set:
            update_dict["quant_layers"] = metadata["config"].training.quant_layers
        for field in ("w_bit", "group_size"):
            if field not in running_config.model_fields_set:
                update_dict[field] = getattr(metadata["config"].training, field)
        if "quant_exclude_modules" not in running_config.model_fields_set:
            update_dict["quant_exclude_modules"] = metadata["config"].training.quant_exclude_modules
        if "autoround_packing_format" not in running_config.model_fields_set:
            update_dict["autoround_packing_format"] = metadata["config"].training.autoround_packing_format
        if "autoround_sym" not in running_config.model_fields_set:
            update_dict["autoround_sym"] = metadata["config"].training.autoround_sym
        running_config.update(**update_dict)
        from eole.modules.moe.expert_placement import validate_expert_placement

        validate_expert_placement(running_config)

        # Build vocabs
        vocabs = dict_to_vocabs(metadata["vocab"])

        # Build model
        model = cls.build(model_config, vocabs, running_config)

        # Setup device
        device, tp_offset = model._setup_device_and_offset(running_config, device_id)

        # Load weights
        logger.info("Loading data into the model")
        CheckpointLoader(model, running_config=running_config, vocabs=vocabs, metadata=metadata).load(
            model_path, device=device, tp_offset=tp_offset, strict=True
        )

        # Apply inference-specific setup
        model._prepare_for_inference(running_config)

        del metadata
        return model, vocabs, model_config

    def maybe_quantize(self, running_config):
        # -> at some point we need to retrieve such opts from metadata
        nonlora_to_quant = [
            layer
            for layer in getattr(running_config, "quant_layers", [])
            if layer not in getattr(running_config, "lora_layers", [])
        ]
        if hasattr(running_config, "quant_layers") and len(nonlora_to_quant) > 0:
            # For models with a vision encoder, only quantize the decoder.
            # Vision encoder weights are full-precision and must not be replaced.
            is_vision_model = (
                hasattr(self, "encoder") and self.encoder is not None and isinstance(self.encoder, VisionEncoder)
            )
            # Do not recurse through a vision encoder: its full-precision
            # projection names overlap with decoder names.  MTP heads belong to
            # the text model, however, and must receive the same replacements
            # as the decoder when their checkpoint stores qweight/qzeros/scales.
            quant_targets = [self.decoder] if is_vision_model else [self]
            if is_vision_model and hasattr(self, "mtp_heads"):
                quant_targets.extend(self.mtp_heads)

            quant_names = sorted({layer.rsplit(".", 1)[-1] for layer in nonlora_to_quant})
            logger.info("%s compression of layers %s", running_config.quant_type, quant_names)
            logger.debug("Quantization selection: %s", nonlora_to_quant)

            from eole.modules.quant import apply_quant_backend

            if not apply_quant_backend(
                running_config.quant_type, self, running_config, quant_targets, nonlora_to_quant
            ):
                logger.info("compression type %s not supported." % running_config.quant_type)

    def maybe_lora(self, running_config):
        mark_lora = False
        if hasattr(running_config, "lora_layers") and len(running_config.lora_layers) > 0:
            # I think we need to allow encoder freezing while training LoRa
            # if running_config.freeze_encoder or running_config.freeze_decoder:
            #    raise ValueError("Cannot use LoRa with Enc/Dec-oder freezing")
            for layer in running_config.lora_layers:
                if hasattr(running_config, "quant_layers") and layer in running_config.quant_layers:
                    quant_type = running_config.quant_type
                else:
                    quant_type = None
                logger.info("Adding LoRa layers for %s quant %s" % (layer, quant_type))
                # try to do this inplace, not sure it'll work
                # alternative could be to make without recursion if possible
                replace_lora_linear(
                    self,
                    r=running_config.lora_rank,
                    lora_alpha=running_config.lora_alpha,
                    lora_dropout=running_config.lora_dropout,
                    layer=layer,
                    quant_type=quant_type,
                    use_ckpting=running_config.use_ckpting,
                )
            mark_lora = True
        if hasattr(running_config, "lora_embedding") and running_config.lora_embedding:
            logger.info("Adding LoRa Embeddings")
            # same, trying inplace
            replace_lora_embedding(self, r=running_config.lora_rank, lora_alpha=running_config.lora_alpha)
            mark_lora = True

        if mark_lora:
            mark_only_lora_as_trainable(self, bias="lora_only")

    def build_generator(self, model_config, running_config, vocabs):
        # patched to make it work with decoder config, but might be improved
        loop = getattr(model_config.decoder, "layer_loop", None)
        if loop is not None:
            from eole.modules.looped.looped_transformer import SoftcappedLinear

            self.generator = skip_init(
                SoftcappedLinear,
                model_config.decoder.hidden_size,
                len(vocabs["tgt"]),
                loop.output_vocab_size,
                loop.logit_softcap,
            )
            return
        self.generator = skip_init(
            nn.Linear,
            in_features=model_config.decoder.hidden_size,
            out_features=len(vocabs["tgt"]),
            bias=model_config.generator_bias,
        )
        # TODO: when share_decoder_embeddings generator should be adjusted to lora_embeddings A/B
        if model_config.share_decoder_embeddings:
            self.generator.weight = self.tgt_emb.embeddings.weight
        elif hasattr(running_config, "lora_embedding") and running_config.lora_embedding:
            logger.info("Generator and decoder not tied Adding LoRa Generator")
            replace_lora_linear(
                self,
                r=running_config.lora_rank,
                lora_alpha=running_config.lora_alpha,
                lora_dropout=running_config.lora_dropout,
                layer="generator",
                quant_type=None,
                use_ckpting=running_config.use_ckpting,
            )
            mark_only_lora_as_trainable(self, bias="lora_only")

        apply_logit_softcap(self.generator, getattr(model_config.decoder, "final_logit_softcap", None))

    def init_weights(self, running_config):
        match running_config.param_init_method:
            case "normal":
                for name, module in self.named_modules():
                    for param_name, param in module.named_parameters():
                        if param_name == "weight" and param.dim() > 1:
                            normal_(module.weight, mean=0.0, std=running_config.param_init)
                        elif param_name == "bias":
                            zeros_(param)
            case "uniform":
                # taken from legacy code, we might want to zero bias for coherence
                for param in self.parameters():
                    uniform_(param, -running_config.param_init, running_config.param_init)
            case "xavier_uniform":
                for module in self.modules():
                    for param_name, param in module.named_parameters():
                        if param_name == "weight" and param.dim() > 1:
                            xavier_uniform_(param)
                        elif param_name == "bias":
                            zeros_(param)

    def forward(self, src, tgt, src_len, with_align=False, **kwargs):
        """Forward propagate a `src` and `tgt` pair for training.

        Args:
            src (Tensor): A source sequence passed to encoder.
                Typically for input this will be a padded `LongTensor`
                of size ``(batch, len)``. However, may be an
                image or other generic input depending on encoder.
            tgt (LongTensor): A target sequence passed to decoder.
                Size ``(batch, tgt_len)``.
            src_len(LongTensor): The src lengths, pre-padding ``(batch,)``.
            with_align (Boolean): A flag indicating whether output alignment,
                Only valid for transformer decoder.

        Returns:
            (FloatTensor, dict[str, FloatTensor]):

            * decoder output ``(batch, tgt_len, hidden)``
            * dictionary of attention weights ``(batch, tgt_len, src_len)``"""

        raise NotImplementedError

    def compute_log_probs(self, src, tgt, src_len, **kwargs):
        """Compute per-token log-probabilities for a given src/tgt pair.

        Runs the model forward and applies the generator + log-softmax to
        obtain log-probabilities over the vocabulary at each target position.
        This is useful for RL policy gradient methods and KL-divergence
        computation against a reference model.

        Args:
            src (Tensor): Source input ``(batch, src_len)`` or appropriate format.
                Ignored for decoder-only (LM) models, which decode ``tgt`` directly.
            tgt (LongTensor): Target sequence ``(batch, tgt_len)``.
            src_len (LongTensor): Lengths ``(batch,)`` of the sequence passed as the
                first positional argument to ``forward()``. For encoder-decoder models
                this is the source lengths; for decoder-only (LM) models ``tgt`` is
                routed into that first slot, so ``src_len`` must be the lengths of
                ``tgt`` (not the original ``src``) in that case.
            **kwargs: Additional arguments passed to forward (e.g. images, prefix_len).

        Returns:
            A dict with:
                - 'log_probs': ``(batch, tgt_len - tgt_shift, vocab_size)`` log-probabilities,
                  in the model's native (generator output) dtype. Cast to float32 if higher
                  precision is needed (e.g. KL-divergence against a reference model).
                - 'token_log_probs': ``(batch, tgt_len - tgt_shift)`` log-probs of actual target tokens
                - 'dec_out': raw decoder output ``(batch, tgt_len, hidden)``
                - 'estim': estimator output (or None)
        """
        if self.generator is None:
            raise RuntimeError(
                "compute_log_probs() requires a generator head, but this model "
                "has generator=None (e.g. encoder-only models)."
            )
        if self.is_decoder_only:
            # Decoder-only LMs embed/decode their first positional argument
            # and ignore the second (cf. DecoderModel.forward). Route ``tgt``
            # (the sequence we want log-probs for) into that first slot
            # instead of ``src``, to avoid silently computing logits for
            # ``src`` while gathering token log-probs from ``tgt``.
            dec_out, attns, estim = self.forward(tgt, None, src_len, **kwargs)
        else:
            dec_out, attns, estim = self.forward(src, tgt, src_len, **kwargs)

        # Apply generator to get logits over vocabulary
        # dec_out: (batch, tgt_len, hidden) -> logits: (batch, tgt_len, vocab_size)
        logits = self.generator(dec_out)

        # Compute log-softmax in the generator's native dtype (matches the inference
        # path, cf. eole.predict.inference). Callers needing higher precision (e.g.
        # KL-divergence against a reference model) should cast the result themselves;
        # forcing float32 here would needlessly double the memory of a (batch, tgt_len,
        # vocab_size) tensor for every call.
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

        # Gather log-probs of actual target tokens
        # tgt_shift: for NMT models shift=1 (ignore BOS), for LM shift=0
        tgt_shifted = tgt[:, self.tgt_shift :]
        # Align tgt_shifted length with dec_out length in case they differ
        seq_len = min(tgt_shifted.size(1), log_probs.size(1))
        tgt_shifted = tgt_shifted[:, :seq_len]
        log_probs = log_probs[:, :seq_len, :]
        # Create padding mask (padding tokens should not contribute to log-probs)
        # Use tgt_pad_idx if available (EncoderDecoderModel), otherwise fall back to pad_idx
        pad_idx = getattr(self, "tgt_pad_idx", getattr(self, "pad_idx", 1))
        padding_mask = tgt_shifted.ne(pad_idx)
        # Clamp indices for gather (padding positions will be masked out)
        tgt_clamped = tgt_shifted.clamp(min=0)
        token_log_probs = log_probs.gather(2, tgt_clamped.unsqueeze(2)).squeeze(2)
        # Zero out log-probs at padding positions (match token_log_probs dtype to
        # avoid an unnecessary upcast to float32).
        token_log_probs = token_log_probs * padding_mask.to(token_log_probs.dtype)

        return {
            "log_probs": log_probs,
            "token_log_probs": token_log_probs,
            "padding_mask": padding_mask,
            "dec_out": dec_out,
            "estim": estim,
        }

    def update_dropout(self, dropout, attention_dropout):
        raise NotImplementedError

    def _checkpoint_key_for_param(self, full_name):
        return full_name

    def count_parameters(self, log=print):
        """Count number of parameters in model (& print with `log` callback).

        Returns: (int, int)
            encoder side parameter count
            decoder side parameter count"""
        trainable = defaultdict(int)
        non_trainable = defaultdict(int)
        emb, enc, dec, gen, other = 0, 0, 0, 0, 0
        for name, param in self.named_parameters():
            if "encoder" in name:
                enc += param.nelement()
            elif "decoder" in name:
                dec += param.nelement()
            elif "embeddings" in name:
                emb += param.nelement()
            elif "generator" in name:
                gen += param.nelement()
            else:
                # mostly zero, but might be useful to grab edge cases
                other += param.nelement()
            if param.requires_grad:
                trainable[str(param.dtype)] += param.numel()
            else:
                non_trainable[str(param.dtype)] += param.numel()

        if callable(log):
            log("embeddings: {}".format(emb))
            log("encoder: {}".format(enc))
            log("decoder: {}".format(dec))
            log("generator: {}".format(gen))
            log("other: {}".format(other))
            log("* number of parameters: {}".format(emb + enc + dec + gen + other))
            log("Trainable parameters = %s" % str(dict(trainable)))
            log("Non trainable parameters = %s" % str(dict(non_trainable)))


class EncoderDecoderModel(BaseModel):
    """EncoderDecoderModel Class
    See :class:`~eole.models.BaseModel` for options."""

    def __init__(self, **kwargs):
        super(EncoderDecoderModel, self).__init__(**kwargs)
        self.tgt_shift = 1
        self.src_pad_idx = self.src_emb.word_padding_idx
        self.tgt_pad_idx = self.tgt_emb.word_padding_idx
        # we might want to disable this constructor some way
        if self.encoder is None or self.decoder is None:
            raise ValueError("A EncoderDecoderModel requires both an Encoder and a Decoder")
        if self.add_estimator:
            self.estimator = FeedForward(self.hidden_size)

    @classmethod
    def build_blocks(cls, model_config, vocabs, running_config=None):
        src_emb = build_src_emb(model_config, vocabs, running_config=running_config)
        encoder = build_encoder(model_config, running_config=running_config)
        tgt_emb = build_tgt_emb(
            model_config,
            vocabs,
            running_config=running_config,
            share_embeddings=model_config.share_embeddings,
            src_emb=src_emb,
        )
        # Not sure if there is a better way to handle this
        model_config.decoder.with_cross_attn = True
        decoder = build_decoder(model_config, running_config=running_config)
        return cls(
            encoder=encoder,
            decoder=decoder,
            src_emb=src_emb,
            tgt_emb=tgt_emb,
            add_estimator=model_config.add_estimator,
            estimator_type=model_config.estimator_type,
            hidden_size=model_config.decoder.hidden_size,
        )
        # from there, the base blocks exist, and the rest is done in the from_opt from base class

    def forward(self, src, tgt, src_len, with_align=False, **kwargs):
        """An EncoderDecoderModel forward the src side to the encoder.
        Then the output of encoder ``enc_out`` is forwarded to the
        decoder along with the target excluding the last token.
        The decoder state is initiliazed with:
        * enc_final_hs in the case of RNNs
        * enc_out + enc_final_hs in the case of CNNs
        * src in the case of Transformer"""
        src_pad_mask = src.eq(self.src_pad_idx).unsqueeze(1)  # [B, 1, T_src]
        enc_out, enc_final_hs = self.encoder(
            self.src_emb(src),
            pad_mask=src_pad_mask,
        )
        self.decoder.init_state(src=src, enc_out=enc_out, enc_final_hs=enc_final_hs)
        dec_in = tgt[:, :-1]
        tgt_pad_mask = dec_in.eq(self.tgt_pad_idx).unsqueeze(1)  # [B, 1, T_tgt]

        dec_out, attns = self.decoder(
            self.tgt_emb(dec_in),
            enc_out=enc_out,
            with_align=with_align,
            src_pad_mask=src_pad_mask,
            tgt_pad_mask=tgt_pad_mask,
        )

        if self.add_estimator:  # we take the average of dec_out using the pad mask
            if self.estimator_type == "average":
                pad_mask2 = ~dec_in.eq(self.tgt_pad_idx)
                in_estim2 = (dec_out * pad_mask2.unsqueeze(-1).float()).sum(dim=1) / pad_mask2.sum(
                    dim=1, keepdim=True
                ).float()
            elif self.estimator_type == "last_token":
                # assumes left padding so -1 is the real last token (not eos)
                in_estim2 = dec_out[:, -1, :]
            else:
                raise ValueError("Estimator type should be average or last token")
            estim = self.estimator(in_estim2.to(dec_out.dtype)).squeeze(-1)
        else:
            estim = None

        return ModelOutput(dec_out=dec_out, attns=attns, estim=estim)

    def update_dropout(self, dropout, attention_dropout):
        self.encoder.update_dropout(dropout, attention_dropout)
        self.src_emb.update_dropout(dropout)
        self.decoder.update_dropout(dropout, attention_dropout)
        self.tgt_emb.update_dropout(dropout)


class EncoderDecoderScoringModel(EncoderDecoderModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        model_config = kwargs.get("model_config")
        vocabs = kwargs.get("vocabs")
        self.model_config = model_config
        self.vocabs = vocabs
        self.scoring_type = getattr(model_config, "scoring_type", "token_regression")
        self.input_mode = getattr(model_config, "input_mode", "reference")
        self.default_input_mode = getattr(model_config, "default_input_mode", self.input_mode)
        self.supported_input_modes = list(getattr(model_config, "supported_input_modes", [self.input_mode]))
        self.input_templates = dict(getattr(model_config, "input_templates", {"reference": "{src} {tgt} {ref}"}))
        self.requires_reference = bool(getattr(model_config, "requires_reference", True))
        self.strip_eos = bool(getattr(model_config, "strip_eos", True))
        self.score_token_id = int(getattr(model_config, "score_token_id", 250089))
        self.score_position = int(getattr(model_config, "score_position", 0))
        self.decoder_input_length = int(getattr(model_config, "decoder_input_length", 2))
        self.score_min = float(getattr(model_config, "score_min", 0.0))
        self.score_max = float(getattr(model_config, "score_max", 25.0))
        self.max_length = int(getattr(model_config, "max_length", 1536))
        self.output_scale = bool(getattr(model_config, "output_scale", True))

        for layer in getattr(self.decoder, "transformer_layers", []):
            context_attn = getattr(layer, "context_attn", None)
            if context_attn is not None:
                context_attn.relative_attention_bias = None

        specials = vocabs["specials"]
        self.pad_idx = vocabs["src"].lookup_token(specials["pad_token"])
        self.eos_id = vocabs["src"].lookup_token(specials["eos_token"])
        decoder_start_token = vocabs.get("decoder_start_token") or specials.get("bos_token") or specials["pad_token"]
        self.decoder_start_id = vocabs["tgt"].lookup_token(decoder_start_token)

    @staticmethod
    def _normalize_compute_dtype(compute_dtype):
        if compute_dtype is None:
            return torch.float32
        if isinstance(compute_dtype, torch.dtype):
            return compute_dtype
        return TORCH_DTYPES[str(compute_dtype)]

    @staticmethod
    def _runtime_config(model_dir, model_config, compute_dtype):
        dtype = EncoderDecoderScoringModel._normalize_compute_dtype(compute_dtype)
        return build_scorer_inference_config(model_dir, dtype)

    @classmethod
    def from_model_dir(cls, model_dir, device=None, compute_dtype=None):
        model, _, _ = cls.for_inference(model_path=model_dir, device=device, compute_dtype=compute_dtype)
        return model

    @classmethod
    def for_inference(cls, running_config=None, device_id=0, model_path=None, device=None, compute_dtype=None):
        model_dir = model_path or running_config.model_path[0]
        metadata = get_metadata(model_dir)
        model_config = metadata["config"].model
        if model_config.architecture != "transformer_encoder_decoder_scorer":
            raise ValueError(
                "Expected a transformer_encoder_decoder_scorer model, " f"got architecture={model_config.architecture}"
            )
        vocabs = dict_to_vocabs(metadata["vocab"])

        if running_config is None:
            running_config = cls._runtime_config(model_dir, model_config, compute_dtype)
        else:
            update_dict = {"model": model_config}
            if hasattr(running_config, "model_fields_set") and hasattr(running_config, "update"):
                training_config = metadata["config"].training
                if "quant_type" not in running_config.model_fields_set:
                    update_dict["quant_type"] = training_config.quant_type
                if "quant_layers" not in running_config.model_fields_set:
                    update_dict["quant_layers"] = training_config.quant_layers
                if "quant_exclude_modules" not in running_config.model_fields_set:
                    update_dict["quant_exclude_modules"] = training_config.quant_exclude_modules
                if "autoround_packing_format" not in running_config.model_fields_set:
                    update_dict["autoround_packing_format"] = training_config.autoround_packing_format
                if "autoround_sym" not in running_config.model_fields_set:
                    update_dict["autoround_sym"] = training_config.autoround_sym
                running_config.update(**update_dict)

        if device is not None:
            resolved_device = torch.device(device)
        elif isinstance(device_id, (str, torch.device)):
            resolved_device = torch.device(device_id)
        else:
            resolved_device = get_device(device_id=device_id)

        model = cls.build(model_config, vocabs, running_config)
        _, tp_offset = model._setup_device_and_offset(running_config, device_id)
        if resolved_device == torch.device("cpu"):
            tp_offset = 0

        logger.info("Loading data into the model")
        CheckpointLoader(model, running_config=running_config, vocabs=vocabs, metadata=metadata).load(
            model_dir, device=resolved_device, tp_offset=tp_offset, strict=True
        )
        model._prepare_for_inference(running_config)
        del metadata
        return model, vocabs, model_config

    def validate_input_mode(self, input_mode):
        if input_mode not in self.supported_input_modes:
            supported = ", ".join(self.supported_input_modes)
            raise ValueError(
                "Encoder-decoder scorer model does not support "
                f"input_mode={input_mode!r}. Supported modes: {supported}."
            )

    @classmethod
    def build_blocks(cls, model_config, vocabs, running_config=None):
        src_emb = build_src_emb(model_config, vocabs, running_config=running_config)
        encoder = build_encoder(model_config, running_config=running_config)
        tgt_emb = build_tgt_emb(
            model_config,
            vocabs,
            running_config=running_config,
            share_embeddings=model_config.share_embeddings,
            src_emb=src_emb,
        )
        model_config.decoder.with_cross_attn = True
        decoder = build_decoder(model_config, running_config=running_config)
        return cls(
            encoder=encoder,
            decoder=decoder,
            src_emb=src_emb,
            tgt_emb=tgt_emb,
            hidden_size=model_config.decoder.hidden_size,
            model_config=model_config,
            vocabs=vocabs,
        )

    def _encode_ids_batch(self, ids_batch, device):
        lengths = [len(ids) for ids in ids_batch]
        max_len = max(lengths) if lengths else 0
        padded = []
        for ids in ids_batch:
            padded.append(ids + [self.pad_idx] * (max_len - len(ids)))
        return torch.tensor(padded, dtype=torch.long, device=device)

    @torch.inference_mode()
    def predict_scores(self, rows):
        if not rows:
            return torch.tensor([])
        device = next(self.parameters()).device
        src = self._encode_ids_batch([row["input_ids"] for row in rows], device)
        src_pad_mask = src.eq(self.pad_idx).unsqueeze(1)
        enc_out, enc_final_hs = self.encoder(self.src_emb(src), pad_mask=src_pad_mask)

        # Some decoder implementations route length-1 inputs through cache decoding paths.
        dec_in = torch.full(
            (src.size(0), self.decoder_input_length), self.decoder_start_id, dtype=torch.long, device=device
        )
        tgt_pad_mask = dec_in.eq(self.tgt_pad_idx).unsqueeze(1)
        self.decoder.init_state(src=src, enc_out=enc_out, enc_final_hs=enc_final_hs)
        dec_out, _ = self.decoder(
            self.tgt_emb(dec_in),
            enc_out=enc_out,
            src_pad_mask=src_pad_mask,
            tgt_pad_mask=tgt_pad_mask,
        )
        if self.output_scale:
            dec_out = dec_out * (self.hidden_size**-0.5)
        logits = self.generator(dec_out)
        scores = logits[:, self.score_position, self.score_token_id]
        return torch.clamp(scores, self.score_min, self.score_max).detach().cpu()


class MTPDraftingMixin:
    """Inference-time greedy drafting shared by decoder-only and VL models."""

    @torch.no_grad()
    def init_mtp_cache(self, target_hidden, input_ids, max_new_tokens):
        """Prime Qwen's recurrent MTP attention cache from target prefill states."""
        self.clear_mtp_cache()
        if not self.mtp_heads or getattr(self.mtp_heads[0], "emb_norm", None) is None:
            return

        head = self.mtp_heads[0]
        attention = head.layer.self_attn
        batch_size, prompt_len, hidden_size = target_hidden.shape
        prefix_len = max(prompt_len - 1, 0)
        capacity = max(prefix_len + max_new_tokens + 2, 1)
        old_cache = attention.kcache, attention.vcache, attention.cache_leftpad
        attention.kcache = torch.zeros(
            batch_size,
            capacity,
            attention.heads_kv // attention.parallel_gpu,
            attention.dim_per_head,
            device=target_hidden.device,
            dtype=target_hidden.dtype,
        )
        attention.vcache = torch.zeros_like(attention.kcache)
        attention.cache_leftpad = torch.zeros(batch_size, device=target_hidden.device, dtype=torch.int32)
        self._mtp_cache_attention = attention
        self._mtp_cache_old = old_cache
        self._mtp_cache_len = 0
        self._mtp_cache_capacity = capacity
        self._mtp_pending = None

        if prefix_len == 0:
            return

        device = target_hidden.device
        positions = torch.arange(prefix_len, device=device)
        pad_idx = getattr(self, "pad_idx", None)
        rope = getattr(self.decoder, "rope", None)
        position_embeddings = rope.cos_sin[:prefix_len] if rope is not None and rope.cos_sin is not None else None
        cache_seqlens = torch.zeros(batch_size, device=device, dtype=torch.int32)
        use_flash_cache = (
            target_hidden.is_cuda
            and hasattr(attention, "flash_attn_with_kvcache")
            and (pad_idx is None or not input_ids.eq(pad_idx).any())
        )
        mask = None
        if not use_flash_cache:
            key_positions = torch.arange(capacity, device=device)
            mask = (key_positions[None, :] <= positions[:, None])[None, None]
            if pad_idx is not None:
                key_valid = torch.ones(batch_size, capacity, dtype=torch.bool, device=device)
                key_valid[:, :prefix_len] = input_ids[:, 1 : prefix_len + 1].ne(pad_idx) & input_ids[:, :prefix_len].ne(
                    pad_idx
                )
                mask = mask & key_valid[:, None, None, :]
        cache_kwargs = (
            {"cache_seqlens": cache_seqlens}
            if use_flash_cache
            else {"cache_seqlens": cache_seqlens, "cache_slice": positions}
        )
        head(
            target_hidden[:, :prefix_len],
            self.tgt_emb.embeddings(input_ids[:, 1 : prefix_len + 1]),
            attn_mask=None if use_flash_cache else mask,
            position_embeddings=position_embeddings,
            **cache_kwargs,
        )
        self._mtp_cache_len = prefix_len

    def commit_mtp_draft(self, accepted_inputs):
        """Keep only MTP KV entries corresponding to verified input tokens."""
        pending = getattr(self, "_mtp_pending", None)
        if pending is None:
            return
        start, target_inputs = pending
        # Only the first proposal pass uses verified target states. Later
        # recurrent passes use draft states and must be overwritten next cycle,
        # even when the corresponding draft tokens were accepted.
        self._mtp_cache_len = start + target_inputs if accepted_inputs > 0 else start
        self._mtp_pending = None

    def set_mtp_context(self, target_hidden, shifted_tokens, position):
        """Queue the next first proposal pass, as vLLM shifts target inputs.

        Each verified target hidden is paired with its following token. The
        final token is the target correction/bonus, so this block also catches
        up the MTP cache after a fully accepted speculative block.
        """
        if getattr(self, "_mtp_cache_attention", None) is not None:
            self._mtp_refresh = (target_hidden, shifted_tokens, position)

    @torch.no_grad()
    def clear_mtp_cache(self):
        """Release the per-request MTP KV cache and restore prior module state."""
        attention = getattr(self, "_mtp_cache_attention", None)
        if attention is not None:
            attention.kcache, attention.vcache, attention.cache_leftpad = self._mtp_cache_old
        self._mtp_cache_attention = None
        self._mtp_cache_old = None
        self._mtp_cache_len = 0
        self._mtp_cache_capacity = 0
        self._mtp_pending = None
        self._mtp_refresh = None

    @staticmethod
    def _mtp_select_token(logits, parallel_gpu):
        """Take the argmax draft token and keep every rank on the same one."""
        from eole.utils.distributed import broadcast_from_rank_zero

        return broadcast_from_rank_zero(logits.argmax(dim=-1, keepdim=True), parallel_gpu)

    @staticmethod
    def _mtp_record_start(profile_events):
        """Open a profiling window for one MTP step, or nothing when disabled."""
        if profile_events is None:
            return None
        start_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        return start_event

    @staticmethod
    def _mtp_record_end(profile_events, bucket, start_event):
        """Close a profiling window opened by :meth:`_mtp_record_start`."""
        if start_event is None:
            return
        end_event = torch.cuda.Event(enable_timing=True)
        end_event.record()
        profile_events.setdefault(bucket, []).append((start_event, end_event))

    def _mtp_position_embeddings(self, position, length):
        """Slice the rotary table for one MTP pass."""
        rope = getattr(self.decoder, "rope", None)
        if rope is None or rope.cos_sin is None:
            return None
        return rope.cos_sin[position : position + length]

    @torch.no_grad()
    def draft_mtp_tokens(self, hidden, seed_token, position, max_tokens=None, profile_events=None):
        """Draft tokens with native MTP heads and their causal prefix state."""
        if not self.mtp_heads:
            return []
        parallel_gpu = self.mtp_heads[0].layer.self_attn.parallel_gpu
        if getattr(self.mtp_heads[0], "emb_norm", None) is not None:
            return self._draft_mtp_recurrent(
                hidden,
                seed_token,
                position,
                max_tokens,
                profile_events,
                parallel_gpu,
            )
        return self._draft_mtp_static_heads(
            hidden,
            seed_token,
            position,
            max_tokens,
            profile_events,
            parallel_gpu,
        )

    def _draft_mtp_recurrent(self, hidden, seed_token, position, max_tokens, profile_events, parallel_gpu):
        """Draft with one Qwen-style head that is fed its own previous output.

        Like vLLM, the first pass is refreshed from verified target states and
        subsequent draft positions reuse the MTP KV cache.
        """
        draft_count = max_tokens if max_tokens is not None else len(self.mtp_heads)
        head = self.mtp_heads[0]
        attention = getattr(self, "_mtp_cache_attention", None)
        if attention is None:
            # Direct callers without a prefill cache can still request the
            # first draft token, but cannot use recurrent context safely.
            output = head(
                hidden,
                self.tgt_emb.embeddings(seed_token),
                position_embeddings=self._mtp_position_embeddings(position, 1),
            )
            return [self._mtp_select_token(self.generator(output[:, -1, :]), parallel_gpu)]

        start_cache_len = self._mtp_cache_len
        refresh = getattr(self, "_mtp_refresh", None)
        if refresh is not None:
            hidden_states, token, first_position = refresh
            self._mtp_refresh = None
        else:
            hidden_states, token, first_position = hidden, seed_token, position
        first_input_len = hidden_states.size(1)
        if start_cache_len != first_position:
            raise RuntimeError(f"MTP prefix length {start_cache_len} does not match target position {first_position}")
        self._mtp_pending = (start_cache_len, first_input_len)
        use_flash_cache = hidden.is_cuda and hasattr(attention, "flash_attn_with_kvcache")

        drafts = []
        for index in range(draft_count):
            input_len = first_input_len if index == 0 else 1
            cache_index = start_cache_len if index == 0 else start_cache_len + first_input_len + index - 1
            input_position = first_position if index == 0 else position + index
            token_embedding = self.tgt_emb.embeddings(token)
            attn_mask = None
            if not use_flash_cache:
                attn_mask = self._mtp_attention_mask(cache_index, input_len, hidden.device)
            position_embeddings = self._mtp_position_embeddings(input_position, input_len)
            # The window opens after the lookups and covers the cache tensors,
            # so ``mtp_head`` stays comparable with earlier revisions.
            head_start = self._mtp_record_start(profile_events)
            output = head(
                hidden_states,
                token_embedding,
                attn_mask=attn_mask,
                position_embeddings=position_embeddings,
                **self._mtp_cache_kwargs(hidden, cache_index, input_len, use_flash_cache),
            )
            self._mtp_record_end(profile_events, "mtp_head", head_start)
            hidden_states = output[:, -1:, :]
            vocab_start = self._mtp_record_start(profile_events)
            token = self._mtp_select_token(self.generator(hidden_states[:, 0, :]), parallel_gpu)
            self._mtp_record_end(profile_events, "draft_vocab", vocab_start)
            drafts.append(token)
        return drafts

    def _mtp_attention_mask(self, cache_index, input_len, device):
        """Mask the MTP cache window when the FlashAttention path is unavailable.

        FlashAttention's KV-cache kernel gets the causal boundary from
        ``cache_seqlens``, so building a capacity-sized mask there is redundant
        and expensive, especially with long-context cache reservations.
        """
        query_positions = torch.arange(cache_index, cache_index + input_len, device=device)
        mask = torch.arange(self._mtp_cache_capacity, device=device)[None, :] <= query_positions[:, None]
        return mask[None, None]

    def _mtp_cache_kwargs(self, hidden, cache_index, input_len, use_flash_cache):
        """Build the KV-cache tensors of one MTP head call."""
        cache_seqlens = torch.full((hidden.size(0),), cache_index, device=hidden.device, dtype=torch.int32)
        if use_flash_cache:
            return {"cache_seqlens": cache_seqlens}
        return {
            "cache_seqlens": cache_seqlens,
            "cache_slice": torch.arange(cache_index, cache_index + input_len, device=hidden.device),
        }

    def _draft_mtp_static_heads(self, hidden, seed_token, position, max_tokens, profile_events, parallel_gpu):
        """Draft with DeepSeek-style heads, one per draft position.

        Each head is trained for its own position and conditioned on the main
        hidden states rather than on the previous draft output.
        """
        draft_count = min(max_tokens if max_tokens is not None else len(self.mtp_heads), len(self.mtp_heads))
        token = seed_token
        drafts = []
        for head in self.mtp_heads[:draft_count]:
            token_embedding = self.tgt_emb.embeddings(token)
            position_embeddings = self._mtp_position_embeddings(position, 1)
            head_start = self._mtp_record_start(profile_events)
            output = head(hidden, token_embedding, position_embeddings=position_embeddings)
            self._mtp_record_end(profile_events, "mtp_head", head_start)
            vocab_start = self._mtp_record_start(profile_events)
            token = self._mtp_select_token(self.generator(output[:, -1, :]), parallel_gpu)
            self._mtp_record_end(profile_events, "draft_vocab", vocab_start)
            drafts.append(token)
        return drafts


class DecoderModel(MTPDraftingMixin, BaseModel):
    """DecoderModel Class
    Currently TransformerLMDecoder is the only LM decoder implemented

    Args:
        decoder (eole.decoders.TransformerLMDecoder): a transformer decoder"""

    is_decoder_only = True

    def __init__(self, **kwargs):
        super(DecoderModel, self).__init__(**kwargs)
        self.tgt_shift = 0
        self.pad_idx = self.tgt_emb.word_padding_idx
        if self.encoder is not None:
            raise ValueError("DecoderModel should not be used" "with an encoder")
        if self.decoder is None:
            raise ValueError("DecoderModel requires a Decoder")
        if self.add_estimator:
            self.estimator = FeedForward(self.hidden_size)
        # MTP heads are stored as a ModuleList (empty when disabled)
        mtp_heads = kwargs.get("mtp_heads", None)
        if mtp_heads is not None:
            self.mtp_heads = mtp_heads
        else:
            self.mtp_heads = nn.ModuleList()

    @classmethod
    def build_blocks(cls, model_config, vocabs, running_config=None):
        tgt_emb = build_tgt_emb(model_config, vocabs, running_config=running_config)
        decoder = build_decoder(model_config, running_config=running_config)
        # MTP heads are used during training and can also be loaded for
        # inference-time self-speculative decoding.
        num_mtp_heads = getattr(model_config.decoder, "num_mtp_heads", 0)
        mtp_heads = nn.ModuleList()
        if num_mtp_heads > 0:
            for _ in range(num_mtp_heads):
                mtp_heads.append(MTPHead(model_config.decoder, running_config=running_config))
        return cls(
            decoder=decoder,
            tgt_emb=tgt_emb,
            add_estimator=model_config.add_estimator,
            estimator_type=model_config.estimator_type,
            hidden_size=model_config.decoder.hidden_size,
            mtp_heads=mtp_heads,
        )
        # from there, the base blocks exist, and the rest is done in the from_opt from base class

    def forward(self, src, _, src_len, with_align=False, **kwargs):
        """A DecoderModel forward the src side to the decoder along
        with the source lengths vector. It is a decoder only LM (cf GPT-2)"""

        self.decoder.init_state()
        if getattr(self.decoder, "requires_token_ids", False):
            kwargs.setdefault("src_ids", src)
        dec_out, attns = self.decoder(
            self.tgt_emb(src),
            tgt_pad_mask=src.eq(self.pad_idx).unsqueeze(1),
            **kwargs,
        )

        if self.add_estimator:  # we take the average of dec_out using the pad mask
            if self.estimator_type == "average":
                pad_mask2 = ~src.eq(self.pad_idx)
                in_estim2 = (dec_out * pad_mask2.unsqueeze(-1).float()).sum(dim=1) / pad_mask2.sum(
                    dim=1, keepdim=True
                ).float()
            elif self.estimator_type == "last_token":
                # assumes left padding so -1 is the real last token (not eos)
                in_estim2 = dec_out[:, -1, :]
            else:
                raise ValueError("Estimator type should be average or last token")
            estim = self.estimator(in_estim2.to(dec_out.dtype)).squeeze(-1)
        else:
            estim = None

        # MTP auxiliary heads — only active during training
        mtp_outputs = None
        if self.training and len(self.mtp_heads) > 0:
            mtp_outputs = []
            # seq_len is the length of the decoded sequence (tgt_len - 1 for LM)
            seq_len = dec_out.size(1)
            # Detach: auxiliary gradients must not flow into the main decoder
            h_detached = dec_out.detach()
            # Pre-compute RoPE position table once (shared across heads)
            _rope = getattr(self.decoder, "rope", None)
            for k, head in enumerate(self.mtp_heads, start=1):
                # Target embeddings shifted by k positions relative to the
                # input: embed tgt tokens at positions [k : k + seq_len].
                src_len_dim = src.size(1)
                start = k
                end = min(k + seq_len, src_len_dim)
                actual_len = end - start
                if actual_len <= 0:
                    break
                tgt_emb_k = self.tgt_emb.embeddings(src[:, start:end])  # (B, actual_len, H)

                # Build causal + padding mask: (B, 1, actual_len, actual_len)
                # True = attend, False = masked.  Key-dimension padding mask
                # prevents attending to pad positions; causal mask prevents
                # attending to future positions.  A key position is padding
                # if either the hidden state it carries (h_detached, sourced
                # from src[:, :actual_len]) or the shifted embedding combined
                # with it (src[:, start:end]) came from a pad token, so union
                # both padding masks (relevant for left-padded batches).
                hs_pad_m = src[:, :actual_len].eq(self.pad_idx)  # (B, actual_len)
                emb_pad_m = src[:, start:end].eq(self.pad_idx)  # (B, actual_len)
                pad_m = hs_pad_m | emb_pad_m
                causal = torch.tril(
                    torch.ones(actual_len, actual_len, dtype=torch.bool, device=src.device)
                )  # (actual_len, actual_len)
                # (1,1,L,L) & ~(B,1,1,L) → (B,1,L,L): attend where causal & not padding key
                mtp_attn_mask = causal[None, None] & ~pad_m[:, None, None, :]

                # RoPE position embeddings for sequence positions [0, actual_len)
                if _rope is not None and _rope.cos_sin is not None:
                    pos_ids = torch.arange(actual_len, device=src.device)
                    mtp_pos_emb = _rope.cos_sin[pos_ids]  # (actual_len, head_dim)
                else:
                    mtp_pos_emb = None

                mtp_out = head(
                    h_detached[:, :actual_len],
                    tgt_emb_k,
                    attn_mask=mtp_attn_mask,
                    position_embeddings=mtp_pos_emb,
                )
                mtp_outputs.append(mtp_out)

        return ModelOutput(dec_out=dec_out, attns=attns, estim=estim, mtp_outputs=mtp_outputs)

    def update_dropout(self, dropout, attention_dropout):
        self.decoder.update_dropout(dropout, attention_dropout)
        self.tgt_emb.update_dropout(dropout)
        for head in self.mtp_heads:
            head.update_dropout(dropout, attention_dropout)


class EncoderModel(BaseModel):
    """EncoderModel Class
    Currently TransformerEncoder is the only Encoder implemented

    Args:
        encoder (eole.encoders.TransformerEncoder): a transformer encoder"""

    def __init__(self, **kwargs):
        super(EncoderModel, self).__init__(**kwargs)
        self.tgt_shift = 1
        self.pad_idx = self.src_emb.word_padding_idx
        if self.decoder is not None:
            raise ValueError("EncoderModel should not be used" "with a decoder")
        if self.encoder is None:
            raise ValueError("EncoderModel requires an Encoder")
        if self.add_estimator:
            hidden_sizes = kwargs.get("estimator_hidden_sizes") or [3072, 1024]
            activations = kwargs.get("estimator_activations") or "ReLU"
            self.estimator = FeedForward(self.hidden_size, hidden_sizes=hidden_sizes, activations=activations)

        mix = kwargs.get("estimator_layer_mix")
        self.layerwise_attention = None
        if mix is not None:
            if not self.add_estimator or self.estimator_type != "first_token":
                raise ValueError("Encoder estimator layer mixing requires a first-token estimator")
            self.layerwise_attention = LayerwiseAttention(
                num_layers=len(self.encoder.transformer_layers) + 1,
                layer_transformation=mix,
                layer_norm=kwargs.get("estimator_layer_mix_norm", False),
            )

    @classmethod
    def build_blocks(cls, model_config, vocabs, running_config=None):
        src_emb = build_src_emb(model_config, vocabs, running_config=running_config)
        encoder = build_encoder(model_config, running_config=running_config)
        return cls(
            encoder=encoder,
            src_emb=src_emb,
            add_estimator=model_config.add_estimator,
            hidden_size=model_config.encoder.hidden_size,
            estimator_type=model_config.estimator_type,
            estimator_layer_mix=model_config.estimator_layer_mix,
            estimator_layer_mix_norm=model_config.estimator_layer_mix_norm,
            estimator_hidden_sizes=getattr(model_config, "estimator_hidden_sizes", None),
            estimator_activations=getattr(model_config, "estimator_activations", None),
        )
        # from there, the base blocks exist, and the rest is done in the from_opt from base class

    def forward(self, src, _, src_len, with_align=False, **kwargs):
        """An EncoderModel encodes the source sentence to build hidden states"""

        pad_mask = src.eq(self.pad_idx).unsqueeze(1)  # [B, 1, T_src]
        embeddings = self.src_emb(src)
        if self.layerwise_attention is None:
            enc_out, enc_final_hs = self.encoder(embeddings, pad_mask=pad_mask)
        else:
            enc_out, enc_final_hs, hidden_states = self.encoder(
                embeddings, pad_mask=pad_mask, return_hidden_states=True
            )
        if self.add_estimator:
            if self.layerwise_attention is not None:
                attention_mask = ~pad_mask.squeeze(1)
                if self.training and self.layerwise_attention.layer_norm:
                    from torch.utils.checkpoint import checkpoint

                    mixed = checkpoint(
                        self.layerwise_attention, hidden_states, attention_mask, first_token=True, use_reentrant=False
                    )
                else:
                    mixed = self.layerwise_attention(hidden_states, attention_mask, first_token=True)
                in_estim1 = mixed[:, 0, :]
            elif self.estimator_type == "average":
                pad_mask1 = ~src.eq(self.pad_idx)
                in_estim1 = (enc_out * pad_mask1.unsqueeze(-1).float()).sum(dim=1) / pad_mask1.sum(
                    dim=1, keepdim=True
                ).float()
            elif self.estimator_type == "first_token":
                in_estim1 = enc_out[:, 0, :]
            else:
                raise ValueError("Estimator type should be average or first token")
            estim = self.estimator(in_estim1.to(enc_out.dtype)).squeeze(-1)
        else:
            estim = None

        return ModelOutput(dec_out=enc_out, attns=enc_final_hs, estim=estim)

    def update_dropout(self, dropout, attention_dropout):
        self.encoder.update_dropout(dropout, attention_dropout)


class EncoderScoringModel(BaseModel):
    def __init__(self, model_config, encoder, src_emb, device=None, vocabs=None):
        src_vocab = vocabs["src"]
        specials = vocabs["specials"]
        pad_token = specials["pad_token"]
        bos_token = specials["bos_token"]
        eos_token = specials["eos_token"]
        super(EncoderScoringModel, self).__init__(
            encoder=encoder,
            src_emb=src_emb,
            hidden_size=model_config.encoder.hidden_size,
        )
        self.model_config = model_config
        self.vocabs = vocabs
        self.device = torch.device(device) if device is not None else get_device()
        self.scoring_type = getattr(model_config, "scoring_type", "comet")
        self.class_identifier = getattr(model_config, "class_identifier", "regression_metric")
        self.input_segments = list(getattr(model_config, "input_segments", ["mt", "src", "ref"]))
        self.requires_reference = bool(getattr(model_config, "requires_reference", True))
        self.word_layer = getattr(model_config, "word_layer", None)
        self.error_labels = list(getattr(model_config, "error_labels", ["minor", "major", "critical"]))
        self.ids_to_error_label = {0: "O"}
        for idx, label in enumerate(self.error_labels, start=1):
            self.ids_to_error_label[idx] = f"I-{label}"
        self.input_weights_spans = list(getattr(model_config, "input_weights_spans", [0.1667, 0.3333, 0.5]))
        self.score_weights = list(getattr(model_config, "score_weights", [0.12, 0.33, 0.33, 0.22]))
        self.decoding_threshold = getattr(model_config, "decoding_threshold", None)
        max_pos = model_config.encoder.n_positions
        self.max_length = min(max_pos - 2, 512)
        self.max_positions = min(max_pos, 512)
        self.pad_idx = src_vocab.lookup_token(pad_token)
        self.bos_id = src_vocab.lookup_token(bos_token)
        self.eos_id = src_vocab.lookup_token(eos_token)

        layer = getattr(model_config, "layer", "last")
        layerwise_attention = None
        if layer == "mix":
            layerwise_attention = LayerwiseAttention(
                num_layers=model_config.encoder.layers + 1,
                layer_transformation=getattr(model_config, "layer_transformation", "softmax"),
                layer_norm=bool(getattr(model_config, "layer_norm", False)),
            )
        self.representation = RepresentationExtractor(
            layer=layer,
            pool=getattr(model_config, "pool", "avg"),
            layerwise_attention=layerwise_attention,
        )

        self.estimator = FeedForward(
            in_dim=self._estimator_in_dim(),
            hidden_sizes=getattr(model_config, "hidden_sizes", [3072, 1024]),
            activations=getattr(model_config, "activations", "Tanh"),
            final_activation=getattr(model_config, "final_activation", None),
            dropout=float(getattr(model_config, "dropout", 0.1)),
        )
        if self.class_identifier == "xcomet_metric":
            self.hidden2tag = nn.Linear(self.hidden_size, len(self.ids_to_error_label))

    @classmethod
    def build_blocks(cls, model_config, vocabs, running_config=None, checkpoint_dims=None, device=None):
        pad_token = vocabs["specials"]["pad_token"]
        checkpoint_dims = checkpoint_dims or {}
        vocab_size = checkpoint_dims.get("vocab_size", len(vocabs["src"]))
        n_positions = checkpoint_dims.get("n_positions", model_config.embeddings.n_positions)
        src_emb = RobertaEmbeddings(
            word_vec_size=model_config.embeddings.src_word_vec_size,
            word_vocab_size=vocab_size,
            word_padding_idx=vocabs["src"].lookup_token(pad_token),
            dropout=float(getattr(model_config, "dropout", 0.1)),
            n_positions=n_positions,
            token_type_vocab_size=max(1, getattr(model_config.embeddings, "token_type_vocab_size", 1)),
            embedding_layer_norm=bool(getattr(model_config.embeddings, "embedding_layer_norm", False)),
            norm_eps=model_config.norm_eps,
        )
        encoder = build_encoder(model_config, running_config=running_config)
        return cls(model_config=model_config, encoder=encoder, src_emb=src_emb, device=device, vocabs=vocabs)

    @staticmethod
    def _inspect_checkpoint_dims(model_dir):
        shard_path = os.path.join(model_dir, "model.00.safetensors")
        state_dict = load_file(shard_path, device="cpu")
        word_emb = state_dict["encoder.embeddings.word_embeddings.weight"]
        pos_emb = state_dict["encoder.embeddings.position_embeddings.weight"]
        return {
            "vocab_size": int(word_emb.shape[0]),
            "n_positions": int(pos_emb.shape[0]),
        }

    @staticmethod
    def _normalize_compute_dtype(compute_dtype):
        if compute_dtype is None:
            return torch.float32
        if isinstance(compute_dtype, torch.dtype):
            return compute_dtype
        return TORCH_DTYPES[str(compute_dtype)]

    @staticmethod
    def _runtime_config(model_dir, model_config, compute_dtype):
        dtype = EncoderScoringModel._normalize_compute_dtype(compute_dtype)
        return build_scorer_inference_config(model_dir, dtype)

    @classmethod
    def from_model_dir(cls, model_dir, device=None, compute_dtype=None):
        model, _, _ = cls.for_inference(model_path=model_dir, device=device, compute_dtype=compute_dtype)
        return model

    @classmethod
    def for_inference(cls, running_config=None, device_id=0, model_path=None, device=None, compute_dtype=None):
        model_dir = model_path or running_config.model_path[0]
        metadata = get_metadata(model_dir)
        model_config = metadata["config"].model
        if model_config.architecture != "transformer_encoder_scorer":
            raise ValueError(
                f"Expected a transformer_encoder_scorer model, got architecture={model_config.architecture}"
            )
        vocabs = dict_to_vocabs(metadata["vocab"])
        checkpoint_dims = cls._inspect_checkpoint_dims(model_dir)
        if device is not None:
            resolved_device = torch.device(device)
        elif isinstance(device_id, (str, torch.device)):
            resolved_device = torch.device(device_id)
        else:
            resolved_device = get_device(device_id=device_id)
        if running_config is None:
            running_config = cls._runtime_config(model_dir, model_config, compute_dtype)
        model = cls.build_blocks(
            model_config,
            vocabs,
            running_config=running_config,
            checkpoint_dims=checkpoint_dims,
            device=resolved_device,
        )
        keyfound = CheckpointLoader(model, running_config=running_config, vocabs=vocabs, metadata=metadata).load(
            model_dir, device=resolved_device, strict=True
        )
        model._validate_strict_checkpoint_load(keyfound)
        model.to(model.device)
        model.eval()
        return model, vocabs, model.model_config

    def _estimator_in_dim(self):
        if self.scoring_type == "pooled_regression":
            return self.hidden_size
        if self.class_identifier in {"unified_metric", "xcomet_metric"}:
            return self.hidden_size
        if self.requires_reference:
            return self.hidden_size * 6
        return self.hidden_size * 4

    def _checkpoint_key_for_param(self, full_name):
        if full_name.startswith("src_emb."):
            return "encoder.embeddings." + full_name[len("src_emb.") :]
        if full_name.startswith("representation.layerwise_attention."):
            return "layerwise_attention." + full_name[len("representation.layerwise_attention.") :]
        return full_name

    def _validate_strict_checkpoint_load(self, keyfound):
        expected = {self._checkpoint_key_for_param(key) for key in self.state_dict()}
        loaded = set(keyfound)
        checkpoint_keys = set(getattr(self, "_last_loaded_checkpoint_keys", set()))
        missing = sorted(expected - loaded)
        extra = sorted(checkpoint_keys - loaded)
        if missing or extra:
            pieces = []
            if missing:
                pieces.append("missing keys: " + ", ".join(missing[:10]))
            if extra:
                pieces.append("extra keys: " + ", ".join(extra[:10]))
            raise RuntimeError("Strict checkpoint load failed for EncoderScoringModel (" + "; ".join(pieces) + ")")

    def _encode_ids_batch(self, ids_batch):
        lengths = [len(ids) for ids in ids_batch]
        max_len = max(lengths) if lengths else 0
        padded = []
        masks = []
        for ids in ids_batch:
            pad_len = max_len - len(ids)
            padded.append(ids + [self.pad_idx] * pad_len)
            masks.append([1] * len(ids) + [0] * pad_len)
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long, device=self.device),
            "attention_mask": torch.tensor(masks, dtype=torch.long, device=self.device),
        }

    def _tokens_from_ids(self, token_ids):
        vocab = self.vocabs["src"]
        tokens = []
        for token_id in token_ids:
            if token_id in {self.bos_id, self.eos_id, self.pad_idx}:
                continue
            if hasattr(vocab, "lookup_index"):
                tokens.append(vocab.lookup_index(int(token_id)))
            else:
                tokens.append(str(int(token_id)))
        return "".join(token.replace("▁", " ") for token in tokens).strip()

    def _hidden_states_from_ids(self, ids_batch):
        encoded = self._encode_ids_batch(ids_batch)
        emb = self.src_emb(encoded["input_ids"])
        pad_mask = encoded["input_ids"].eq(self.pad_idx).unsqueeze(1)
        layer = getattr(self.model_config, "layer", "last")
        need_hidden_states = layer != "last" or self.class_identifier == "xcomet_metric"
        if need_hidden_states:
            _, _, hidden_states = self.encoder(emb, pad_mask=pad_mask, return_hidden_states=True)
        else:
            enc_out, _ = self.encoder(emb, pad_mask=pad_mask)
            hidden_states = [enc_out]
        return hidden_states, encoded["attention_mask"]

    def _sentence_embed_from_ids(self, ids_batch):
        hidden_states, attention_mask = self._hidden_states_from_ids(ids_batch)
        return self.representation(hidden_states, attention_mask)

    def _concat_segments_from_ids(self, segments):
        batch = []
        for items in zip(*segments):
            new_sequence = items[0]
            for seq in items[1:]:
                new_sequence = [
                    self.bos_id,
                    *new_sequence[1:-1],
                    self.eos_id,
                    self.eos_id,
                    *seq[1:-1],
                    self.eos_id,
                ]
            if len(new_sequence) > self.max_positions:
                new_sequence = new_sequence[: self.max_positions]
            batch.append(new_sequence)
        return batch

    def _unified_forward_from_ids(self, ids_batch):
        hidden_states, attention_mask = self._hidden_states_from_ids(ids_batch)
        embeddings = self.representation.token_embeddings(hidden_states, attention_mask)
        sentemb = embeddings[:, 0, :]
        score = self.estimator(sentemb).view(-1)
        if self.class_identifier != "xcomet_metric":
            return {"score": score, "features": sentemb}
        word_layer = self.word_layer if self.word_layer is not None else len(hidden_states) - 1
        if word_layer < 0 or word_layer >= len(hidden_states):
            raise ValueError(f"Invalid xCOMET word_layer={word_layer}; model returned {len(hidden_states)} layers")
        return {"score": score, "features": sentemb, "logits": self.hidden2tag(hidden_states[word_layer])}

    def _unified_forward_score_from_ids(self, ids_batch):
        return self._unified_forward_from_ids(ids_batch)["score"]

    @staticmethod
    def _xcomet_seq_len(rows, logits_seq_len):
        return max(min(len(row["mt_ids"]), logits_seq_len) for row in rows)

    def _xcomet_span_text(self, span, mt_text, decode_ids):
        if decode_ids is not None:
            return decode_ids(span["tokens"])
        if mt_text is not None:
            return mt_text[span["offset"][0] : span["offset"][1]]
        return self._tokens_from_ids(span["tokens"])

    def _decode_xcomet_spans(self, subword_probs, input_ids, mt_offsets, mt_texts=None, decode_token_ids=None):
        decoded = []
        if mt_texts is None:
            mt_texts = [None] * len(mt_offsets)
        if decode_token_ids is None:
            decode_token_ids = [None] * len(mt_offsets)
        for sentence_ids, sentence_probs, sentence_offsets, mt_text, decode_ids in zip(
            input_ids, subword_probs, mt_offsets, mt_texts, decode_token_ids
        ):
            error_spans = []
            in_span = False
            span = {}
            for token_id, probs, token_offset in zip(
                sentence_ids[: len(sentence_offsets)], sentence_probs, sentence_offsets
            ):
                if self.decoding_threshold is not None:
                    if torch.sum(probs[1:]) > self.decoding_threshold:
                        probability, label_value = torch.topk(probs[1:], 1)
                        label_value += 1
                    else:
                        probability, label_value = torch.topk(probs[:1], 1)
                else:
                    probability, label_value = torch.topk(probs, 1)
                label_value = label_value.item() if label_value.dim() < 1 else label_value[0].item()
                label = self.ids_to_error_label.get(label_value, "O")
                if label.startswith("I") and not in_span:
                    in_span = True
                    span = {
                        "tokens": [int(token_id.item())],
                        "severity": label.split("-", 1)[1],
                        "offset": list(token_offset),
                        "confidence": [probability.reshape(1)],
                    }
                elif label.startswith("I") and in_span:
                    span["tokens"].append(int(token_id.item()))
                    span["confidence"].append(probability.reshape(1))
                    span["offset"][1] = token_offset[1]
                elif label == "O" and in_span:
                    error_spans.append(span)
                    in_span = False
                    span = {}
            # Match Unbabel COMET: spans are emitted only when closed by an O label.
            # A trailing open span at truncation/EOS is intentionally dropped.
            decoded.append(
                [
                    {
                        "text": self._xcomet_span_text(span, mt_text, decode_ids),
                        "confidence": torch.cat(span["confidence"]).mean().item(),
                        "severity": span["severity"],
                        "start": int(span["offset"][0]),
                        "end": int(span["offset"][1]),
                    }
                    for span in error_spans
                ]
            )
        return decoded

    def _xcomet_mqm_scores(self, error_spans):
        scores = []
        for sentence_spans in error_spans:
            penalty = 0
            for annotation in sentence_spans:
                if annotation["severity"] == "minor":
                    penalty += 1
                elif annotation["severity"] == "major":
                    penalty += 5
                elif annotation["severity"] == "critical":
                    penalty += 10
            scores.append((25 - min(penalty, 25)) / 25)
        return torch.tensor(scores, dtype=torch.float32, device=getattr(self, "device", torch.device("cpu")))

    @torch.inference_mode()
    def predict_xcomet(self, rows):
        if not rows:
            return {"scores": [], "metadata": {"error_spans": []}}
        if self.class_identifier != "xcomet_metric":
            raise ValueError("predict_xcomet requires class_identifier='xcomet_metric'.")
        scores, metadata, _ = self._xcomet_forward(rows)
        return {"scores": scores.detach().cpu().tolist(), "metadata": metadata}

    def _xcomet_forward(self, rows):
        mt = [r["mt_ids"] for r in rows]
        src = [r.get("src_ids", [self.bos_id, self.eos_id]) for r in rows]
        ref = [r.get("ref_ids", [self.bos_id, self.eos_id]) for r in rows]
        segments_by_name = {"mt": mt, "src": src, "ref": ref}
        has_ref = all("ref_ids" in r for r in rows)
        if self.input_segments == ["mt", "src", "ref"] and has_ref:
            candidate_segments = [["mt", "src"], ["mt", "ref"], ["mt", "src", "ref"]]
            outputs = [
                self._unified_forward_from_ids(
                    self._concat_segments_from_ids([segments_by_name[name] for name in segment_names])
                )
                for segment_names in candidate_segments
            ]
            regression_scores = torch.stack(
                [torch.where(o["score"] > 1.0, 1.0, o["score"]) * w for o, w in zip(outputs, self.score_weights[:3])],
                dim=0,
            ).sum(dim=0)
            seq_len = self._xcomet_seq_len(rows, outputs[0]["logits"].shape[1])
            span_probs = [
                nn.functional.softmax(o["logits"], dim=2)[:, :seq_len, :] * w
                for o, w in zip(outputs, self.input_weights_spans)
            ]
            subword_probs = torch.sum(torch.stack(span_probs), dim=0)
            metadata = {
                "src_scores": outputs[0]["score"].detach().cpu().tolist(),
                "ref_scores": outputs[1]["score"].detach().cpu().tolist(),
                "unified_scores": outputs[2]["score"].detach().cpu().tolist(),
            }
        else:
            available_segments = {"mt", "src"}
            if has_ref:
                available_segments.add("ref")
            ordered = [segments_by_name[name] for name in self.input_segments if name in available_segments]
            outputs = [self._unified_forward_from_ids(self._concat_segments_from_ids(ordered))]
            regression_score = torch.where(outputs[0]["score"] > 1.0, 1.0, outputs[0]["score"])
            regression_scores = regression_score * sum(self.score_weights[:3])
            seq_len = self._xcomet_seq_len(rows, outputs[0]["logits"].shape[1])
            subword_probs = nn.functional.softmax(outputs[0]["logits"], dim=2)[:, :seq_len, :]
            metadata = {"src_scores": regression_score.detach().cpu().tolist()}

        default_offsets = [[(0, 0)] * seq_len for _ in rows]
        mt_offsets = [r.get("mt_offsets", default_offsets[i])[:seq_len] for i, r in enumerate(rows)]
        mt_texts = [r.get("mt_text") for r in rows]
        decode_token_ids = [r.get("decode_token_ids") for r in rows]
        mt_input_ids = self._encode_ids_batch(mt)["input_ids"][:, :seq_len]
        error_spans = self._decode_xcomet_spans(
            subword_probs, mt_input_ids, mt_offsets, mt_texts=mt_texts, decode_token_ids=decode_token_ids
        )
        mqm_scores = self._xcomet_mqm_scores(error_spans)
        final_scores = regression_scores + mqm_scores.to(regression_scores.device) * self.score_weights[3]
        metadata["mqm_scores"] = mqm_scores.detach().cpu().tolist()
        metadata["error_spans"] = error_spans
        return final_scores, metadata, outputs

    @torch.inference_mode()
    def comet_head_inputs(self, rows):
        """Return frozen native views, span penalties and scores for head training."""
        if self.class_identifier == "xcomet_metric":
            scores, metadata, outputs = self._xcomet_forward(rows)
            features = torch.stack([output["features"] for output in outputs], dim=1)
            return features, metadata["mqm_scores"], scores
        if self.class_identifier != "unified_metric" or self.input_segments != ["mt", "src"]:
            raise ValueError("COMET head inputs require XCOMET or source+hypothesis Kiwi")
        segments = [[row[name] for row in rows] for name in ("mt_ids", "src_ids")]
        result = self._unified_forward_from_ids(self._concat_segments_from_ids(segments))
        return result["features"].unsqueeze(1), [0.0] * len(rows), result["score"]

    @torch.inference_mode()
    def predict_scores(self, rows):
        if not rows:
            return torch.tensor([])
        if self.scoring_type == "pooled_regression":
            segment_name = self.input_segments[0] if self.input_segments else "mt"
            segment_key = {"mt": "mt_ids", "src": "src_ids", "ref": "ref_ids"}.get(segment_name)
            if segment_key is None:
                raise ValueError(f"Unsupported pooled_regression input segment: {segment_name}")
            if any(segment_key not in r for r in rows):
                raise ValueError(f"pooled_regression requires {segment_name!r} segment ids")
            seg = [r[segment_key] for r in rows]
            rep = self._sentence_embed_from_ids(seg)
            return self.estimator(rep).view(-1).detach().cpu()

        if self.class_identifier == "xcomet_metric":
            return torch.tensor(self.predict_xcomet(rows)["scores"], dtype=torch.float32)

        if self.class_identifier == "unified_metric":
            mt = [r["mt_ids"] for r in rows]
            src = [r.get("src_ids", [self.bos_id, self.eos_id]) for r in rows]
            ref = [r.get("ref_ids", [self.bos_id, self.eos_id]) for r in rows]
            segments_by_name = {"mt": mt, "src": src, "ref": ref}
            if self.input_segments == ["mt", "src", "ref"]:
                candidate_segments = [["mt", "src"], ["mt", "ref"], ["mt", "src", "ref"]]
                all_scores = []
                for segment_names in candidate_segments:
                    ordered = [segments_by_name[name] for name in segment_names]
                    all_scores.append(self._unified_forward_score_from_ids(self._concat_segments_from_ids(ordered)))
                scores = torch.stack(all_scores, dim=0).mean(dim=0)
            else:
                ordered = [segments_by_name[name] for name in self.input_segments if name in segments_by_name]
                scores = self._unified_forward_score_from_ids(self._concat_segments_from_ids(ordered))
            return scores.detach().cpu()

        src_sentemb = self._sentence_embed_from_ids([r["src_ids"] for r in rows])
        mt_sentemb = self._sentence_embed_from_ids([r["mt_ids"] for r in rows])
        if self.requires_reference:
            ref_sentemb = self._sentence_embed_from_ids([r["ref_ids"] for r in rows])
            diff_ref = torch.abs(mt_sentemb - ref_sentemb)
            diff_src = torch.abs(mt_sentemb - src_sentemb)
            prod_ref = mt_sentemb * ref_sentemb
            prod_src = mt_sentemb * src_sentemb
            features = torch.cat((mt_sentemb, ref_sentemb, prod_ref, diff_ref, prod_src, diff_src), dim=1)
        else:
            diff_src = torch.abs(mt_sentemb - src_sentemb)
            prod_src = mt_sentemb * src_sentemb
            features = torch.cat((mt_sentemb, src_sentemb, prod_src, diff_src), dim=1)
        return self.estimator(features).view(-1).detach().cpu()


class VisionEncoderDecoderModel(MTPDraftingMixin, BaseModel):
    """VisionEncoderDecoderModel Class
    See :class:`~eole.models.BaseModel` for options."""

    def __init__(self, **kwargs):
        super(VisionEncoderDecoderModel, self).__init__(**kwargs)
        self.tgt_shift = 1
        self.image_token_id = kwargs.get("image_token_id", None)
        self.patch_size = kwargs.get("patch_size", None)
        self.spatial_merge_size = kwargs.get("spatial_merge_size", None)
        if self.encoder is None or self.decoder is None:
            raise ValueError("A EncoderDecoderModel requires both an Encoder and a Decoder")
        if self.encoder.sam is not None:
            embed_std = 1 / torch.sqrt(torch.tensor(self.hidden_size, dtype=torch.float32))
            self.image_newline = nn.Parameter(torch.randn(self.hidden_size) * embed_std)
            self.view_separator = nn.Parameter(torch.randn(self.hidden_size) * embed_std)
        if self.add_estimator:
            self.estimator = FeedForward(self.hidden_size)
        # Keep MTP heads on vision-language models as well.  Qwen3.5 VL stores
        # these weights in its companion safetensors checkpoint, but the
        # VLM forward pass below does not (yet) implement the corresponding
        # MTP loss path, so these heads are never trained/used here.
        mtp_heads = kwargs.get("mtp_heads", None)
        self.mtp_heads = mtp_heads if mtp_heads is not None else nn.ModuleList()
        if len(self.mtp_heads) > 0:
            logger.warning(
                "num_mtp_heads > 0 is set for this vision-language model, but MTP "
                "auxiliary loss is not implemented for VisionEncoderDecoderModel. "
                "The MTP heads are built/loaded for checkpoint compatibility only "
                "and will not receive gradient updates during training."
            )

    @classmethod
    def build_blocks(cls, model_config, vocabs, running_config=None):
        encoder = build_encoder(model_config, running_config=running_config)
        adapter = build_adapter(model_config, running_config=running_config)
        tgt_emb = build_tgt_emb(
            model_config,
            vocabs,
            running_config=running_config,
            share_embeddings=model_config.share_embeddings,
        )
        decoder = build_decoder(model_config, running_config=running_config)
        num_mtp_heads = getattr(model_config.decoder, "num_mtp_heads", 0)
        mtp_heads = nn.ModuleList(
            [MTPHead(model_config.decoder, running_config=running_config) for _ in range(num_mtp_heads)]
        )
        return cls(
            encoder=encoder,
            decoder=decoder,
            adapter=adapter,
            tgt_emb=tgt_emb,
            add_estimator=model_config.add_estimator,
            hidden_size=model_config.decoder.hidden_size,
            image_token_id=model_config.encoder.image_token_id,
            patch_size=model_config.encoder.patch_size,
            spatial_merge_size=model_config.spatial_merge_size,
            mtp_heads=mtp_heads,
        )
        # from there, the base blocks exist, and the rest is done in the from_opt from base class

    def build_hunyuan_position_ids(self, src, image_locations, image_sizes):
        """
        src: [B, L]
        image_locations: bool mask of same shape as src
        image_sizes: [num_images, 2] with (height_px, width_px)

        This part is specific to HunyunOCR for several reasons:
        - it detects continuous sequences of image_token, so does not work with llava (IMG_BREAK)
        - it supposed one image_token as new line sep (W+1)
        - it adds 2 image_token at the end: H * (W+1) + 2

        """
        B, L = src.shape
        device = src.device
        position_ids = torch.zeros((B, L, 4), device=device, dtype=torch.long)
        ar = torch.arange(L, device=device)
        position_ids[:, :, 0] = ar
        position_ids[:, :, 1] = ar
        position_ids[:, :, 2] = ar
        position_ids[:, :, 3] = 0

        img_ptr = 0  # pointer into image_sizes list

        # --- For each batch item ---
        for b in range(B):
            mask = image_locations[b]  # [L]
            if not mask.any():
                continue
            # ---------- find contiguous blocks of True ----------
            idxs = mask.nonzero(as_tuple=False).squeeze(1)  # sorted positions
            # difference = 1 means contiguous
            breaks = (idxs[1:] != idxs[:-1] + 1).nonzero(as_tuple=False).squeeze(1)
            starts = torch.cat([idxs[:1], idxs[breaks + 1]])
            ends = torch.cat([idxs[breaks], idxs[-1:]])
            for start, end in zip(starts.tolist(), ends.tolist()):
                length = end - start + 1
                H, W = image_sizes[img_ptr] // (self.patch_size * self.spatial_merge_size)
                img_ptr += 1
                HW = H * (W + 1) + 2  # SPECIFIC to HunyuanOCR
                if HW != length:
                    raise ValueError(f"image tokens={length} but H*W={HW} at image {img_ptr - 1}")
                r = torch.arange(length, device=device)
                w = r % (W + 1)  # SPECIFIC to HunyuanOCR
                h = r // (W + 1)  # SPECIFIC to HunyuanOCR
                position_ids[b, start : end + 1, 1] = w
                position_ids[b, start : end + 1, 2] = h
                position_ids[b, start : end + 1, 3] = 0
        return position_ids

    def build_qwen_vl_position_ids(self, src, image_locations, image_sizes):
        """
        Build mRoPE position IDs (3 sections: temporal, height, width) for Qwen3 VL / Qwen3.5 VL.

        Follows the HuggingFace ``get_rope_index`` logic for ``mrope_section = [t, h, w]``:

        * Text tokens at sequential position ``p``: ``(p, p, p)``.
        * Image tokens in a H×W merged-patch grid starting at position ``p``:
          * temporal: ``p`` (constant for still images)
          * height: ``row + p`` (row in ``0..H-1``, each row repeated ``W`` times)
          * width: ``col + p`` (col in ``0..W-1``, repeated ``H`` times)
        * After an image block, the position counter advances by ``max(H, W)`` (not H*W).

        Args:
            src: Token IDs of shape ``(B, L)``.
            image_locations: Boolean mask of shape ``(B, L)`` (True for image-pad tokens).
            image_sizes: Tensor of shape ``(N_images, 2)`` with ``(height_px, width_px)``.

        Returns:
            Position IDs tensor of shape ``(B, L, 3)``.
        """
        B, L = src.shape
        device = src.device
        merge_stride = self.patch_size * self.spatial_merge_size

        position_ids = torch.zeros((B, L, 3), device=device, dtype=torch.long)

        img_ptr = 0  # pointer into image_sizes
        for b in range(B):
            seq_pos = 0
            i = 0
            while i < L:
                if not image_locations[b, i]:
                    # Text token: all 3 dims = sequential position
                    position_ids[b, i, :] = seq_pos
                    seq_pos += 1
                    i += 1
                else:
                    # Start of an image-pad block — find its extent
                    start = i
                    while i < L and image_locations[b, i]:
                        i += 1
                    end = i  # exclusive

                    H_px, W_px = image_sizes[img_ptr].tolist()
                    img_ptr += 1
                    H = H_px // merge_stride  # merged-patch rows
                    W = W_px // merge_stride  # merged-patch cols

                    # height indices: [0,0,...,0, 1,1,...,1, ..., H-1,...,H-1], each repeated W times
                    h_idx = torch.arange(H, device=device).repeat_interleave(W)
                    # width indices: [0,1,...,W-1] repeated H times
                    w_idx = torch.arange(W, device=device).repeat(H)

                    position_ids[b, start:end, 0] = seq_pos  # temporal: constant
                    position_ids[b, start:end, 1] = h_idx + seq_pos  # height offset
                    position_ids[b, start:end, 2] = w_idx + seq_pos  # width offset

                    seq_pos += max(H, W)

        return position_ids

    def embed_vision_language_features(self, src, **kwargs):
        batch_size, seq_len = src.size()
        images = kwargs.get("images", None)
        if images is None or len(images) == 0:
            return self.tgt_emb(src), None

        text_locations = src != self.image_token_id
        image_locations = src == self.image_token_id
        text_features = self.tgt_emb(src[text_locations])
        image_sizes = torch.tensor([[images[i].size(1), images[i].size(2)] for i in range(len(images))])

        if self.encoder.sam is not None:
            sam_patches, _ = self.encoder.sam(images)  # tensor B C H W
            encoded_images, _ = self.encoder(images, sam_patches=sam_patches)
            global_features = torch.cat((encoded_images[:, 1:], sam_patches.flatten(2).permute(0, 2, 1)), dim=-1)
            image_features = self.adapter(global_features, image_sizes=image_sizes)
            b, hw, n_dim = image_features.shape
            h = w = int(hw**0.5)
            image_features = image_features.view(b, h, w, n_dim)
            # Add newline token at the end of each row → shape (b, h, w+1, n_dim)
            newline = self.image_newline.view(1, 1, 1, n_dim).expand(b, h, 1, n_dim)
            image_features = torch.cat([image_features, newline], dim=2)
            # Flatten back to (b, h*(w+1), n_dim)
            image_features = image_features.view(b, -1, n_dim)
            separator = self.view_separator.view(1, 1, n_dim).expand(b, 1, n_dim)
            image_features = torch.cat([image_features, separator], dim=1)
        else:
            encoded_images, _ = self.encoder(images)
            image_features = self.adapter(encoded_images, image_sizes=image_sizes)

        N_img, tokperimg, D_img = image_features.shape
        N_txt = text_features.size(0)

        assert text_features.size(-1) == D_img
        assert batch_size * seq_len == N_txt + N_img * tokperimg, (
            f"seq_len {seq_len} should be equal to N_txt + N_img * tokperimg "
            f"{(N_txt, N_img, tokperimg, image_locations.sum().item())}"
        )

        combined_features = torch.empty(
            (batch_size, seq_len, D_img),
            dtype=text_features.dtype,
            device=text_features.device,
        )
        text_mask = text_locations.unsqueeze(-1).expand_as(combined_features)
        combined_features = combined_features.masked_scatter(text_mask, text_features)
        image_mask = image_locations.unsqueeze(-1).expand_as(combined_features)
        combined_features = combined_features.masked_scatter(image_mask, image_features.view(-1, D_img))

        # TODO: Revisit this when implementing real mRope for Qwen VL (3 sections). This is a temporary solution
        # and may not generalize to other vision-language models with different position encoding schemes.
        if self.adapter.__class__.__name__ == "HunYuanVisionPatchMerger":
            position_ids = self.build_hunyuan_position_ids(src, image_locations, image_sizes)
        elif self.adapter.__class__.__name__ == "Qwen3_5VisionMerger":
            position_ids = self.build_qwen_vl_position_ids(src, image_locations, image_sizes)
        else:
            position_ids = None

        return combined_features, position_ids

    def forward(self, src, tgt, src_len, with_align=False, **kwargs):
        """A DecoderModel forward the src side to the decoder along
        with the source lengths vector. It is a decoder only LM (cf GPT-2)"""

        self.decoder.init_state()
        emb, pos_ids_2d = self.embed_vision_language_features(src, **kwargs)
        dec_in = tgt[:, :-1]
        pad_idx = self.tgt_emb.word_padding_idx
        pad_mask = src.eq(pad_idx).unsqueeze(1)  # [B, 1, T_tgt]
        dec_out, attns = self.decoder(
            emb,
            enc_out=None,
            src_len=src_len,
            with_align=with_align,
            tgt_pad_mask=pad_mask,
            pos_ids_2d=pos_ids_2d,
        )

        if self.add_estimator:  # we take the average of dec_out using the pad mask
            pad_mask2 = ~dec_in.eq(pad_idx)
            in_estim2 = (dec_out * pad_mask2.unsqueeze(-1).float()).sum(dim=1) / pad_mask2.sum(
                dim=1, keepdim=True
            ).float()
            estim = self.estimator(in_estim2.to(dec_out.dtype)).squeeze(-1)
        else:
            estim = None

        return ModelOutput(dec_out=dec_out, attns=attns, estim=estim)

    def update_dropout(self, dropout, attention_dropout):
        self.encoder.update_dropout(dropout, attention_dropout)
        self.src_emb.update_dropout(dropout)
        self.decoder.update_dropout(dropout, attention_dropout)
        self.tgt_emb.update_dropout(dropout)


class Wav2Vec2Model(BaseModel):
    """Encoder-only speech model. Feature extraction does not require a CTC projection."""

    @classmethod
    def build_blocks(cls, model_config, vocabs, running_config=None):
        model = cls(encoder=build_encoder(model_config, running_config))
        size = model_config.ctc_vocab_size
        if size is not None and len(vocabs["tgt"]) != size:
            raise ValueError("Wav2Vec2 vocabulary size does not match the CTC head.")
        model.ctc_head = nn.Linear(model_config.encoder.hidden_size, size) if size is not None else None
        return model

    def _prepare_for_inference(self, running_config):
        super()._prepare_for_inference(running_config)
        nn.utils.parametrize.remove_parametrizations(self.encoder.position, "weight")

    def forward(self, waveform):
        """Return contextual speech features [batch, frames, hidden]."""
        return ModelOutput(self.encoder(waveform)[0])

    def emissions(self, waveform):
        """Return unnormalised CTC logits [batch, frames, classes]."""
        if self.ctc_head is None:
            raise ValueError("Wav2Vec2 transcription and alignment require a CTC head.")
        return self.ctc_head(self(waveform).dec_out)


class AudioAlignmentModel(BaseModel):
    """Audio encoder and timing heads, usable without a transcription decoder."""

    @staticmethod
    def for_alignment(model_config, running_config, device):
        """Load only the encoder prefix through the last alignment tap and the heads."""
        head = AudioAlignmentHead(model_config.encoder, model_config.alignment_head)
        layers = max(head.required_layers(refine=True)) + 1
        config = model_config.model_copy(deep=True)
        config.encoder.layers = layers
        model = AudioAlignmentModel(encoder=build_encoder(config, running_config))
        model.alignment_head = head
        shards, keys = load_safetensors_shards(running_config.get_model_path())
        selected = {key: keys[key] for key in model.state_dict() if key in keys}
        CheckpointLoader(model, running_config).load_shards(shards, selected, device=device, strict=True)
        model._prepare_for_inference(running_config)
        return model

    def encode_for_alignment(self, features, lengths, *, refine):
        """Return only the encoder states required to time a supplied transcript."""
        layers = self.alignment_head.required_layers(refine)
        _, hidden = self.encoder(features, lengths=lengths, return_layers=layers, layers_only=True)
        return hidden


class AudioEncoderDecoderModel(AudioAlignmentModel):
    """AudioEncoderDecoderModel for speech-to-text models.

    Audio encoder (no src_emb) + text decoder with cross-attention.
    See :class:`~eole.models.BaseModel` for options."""

    def __init__(self, **kwargs):
        super(AudioEncoderDecoderModel, self).__init__(**kwargs)
        self.encoder_projection = kwargs.get("encoder_projection")
        self.alignment_head = kwargs.get("alignment_head")
        self.tgt_shift = kwargs.get("tgt_shift", 1)
        self.tgt_pad_idx = self.tgt_emb.word_padding_idx
        if self.encoder is None or self.decoder is None:
            raise ValueError("An AudioEncoderDecoderModel requires both an Encoder and a Decoder")
        if self.add_estimator:
            self.estimator = FeedForward(self.hidden_size)

    @classmethod
    def build_blocks(cls, model_config, vocabs, running_config=None):
        encoder = build_encoder(model_config, running_config=running_config)
        tgt_emb = build_tgt_emb(
            model_config,
            vocabs,
            running_config=running_config,
        )
        model_config.decoder.with_cross_attn = True
        decoder = build_decoder(model_config, running_config=running_config)
        projection = None
        if model_config.encoder.hidden_size != model_config.decoder.hidden_size:
            projection = nn.Linear(model_config.encoder.hidden_size, model_config.decoder.hidden_size, bias=False)
        alignment = getattr(model_config, "alignment_head", None)
        prompt = getattr(model_config, "decoder_prompt", None)
        return cls(
            tgt_shift=len(prompt) if prompt else 1,
            encoder=encoder,
            decoder=decoder,
            tgt_emb=tgt_emb,
            encoder_projection=projection,
            alignment_head=AudioAlignmentHead(model_config.encoder, alignment) if alignment else None,
            add_estimator=model_config.add_estimator,
            hidden_size=model_config.decoder.hidden_size,
        )

    def _apply_freezing(self, running_config):
        super()._apply_freezing(running_config)
        if self.alignment_head is not None:
            # Transcripts provide no supervision for CTC or boundary prediction.
            self.alignment_head.requires_grad_(False)

    def _prepare_for_inference(self, running_config):
        super()._prepare_for_inference(running_config)
        if self.alignment_head is not None:
            for name in self.alignment_head.state_dict():
                if f"alignment_head.{name}" not in self._last_loaded_checkpoint_keys:
                    raise ValueError(f"Missing alignment_head.{name}; reconvert the audio checkpoint.")
            # Keep only the small boundary network in FP32, not the entire CTC vocabulary.
            self.alignment_head.boundary.float()

    def encode_audio(self, features, lengths, *, with_alignment=False, refine_alignment=True):
        """Return decoder memory, valid lengths and optional unprojected alignment states."""
        layers = self.alignment_head.required_layers(refine_alignment) if with_alignment else ()
        enc_out, hidden = self.encoder(features, lengths=lengths, return_layers=layers)
        if self.encoder_projection is not None:
            enc_out = self.encoder_projection(enc_out)
        return enc_out, self.encoder.output_lengths(lengths, enc_out), hidden

    def forward(self, src, tgt, src_len, with_align=False, **kwargs):
        """Forward pass: encode mel features, decode with cross-attention."""
        enc_out, src_len, _ = self.encode_audio(src, src_len)
        dec_in = tgt[:, :-1]
        tgt_pad_mask = dec_in.eq(self.tgt_pad_idx).unsqueeze(1)

        src_pad_mask = sequence_mask(src_len, enc_out.size(1)).unsqueeze(1)
        dec_out, attns = self.decoder(
            self.tgt_emb(dec_in),
            enc_out=enc_out,
            with_align=with_align,
            tgt_pad_mask=tgt_pad_mask,
            src_pad_mask=src_pad_mask,
        )

        # The last forced token predicts the first transcript token, tgt[:, tgt_shift].
        if self.tgt_shift > 1:
            start = self.tgt_shift - 1
            dec_out = dec_out[:, start:].contiguous()
            for name in ("std", "align"):
                if attns.get(name) is not None:
                    attns[name] = attns[name][:, start:]
        return ModelOutput(dec_out=dec_out, attns=attns)

    def update_dropout(self, dropout, attention_dropout):
        self.encoder.update_dropout(dropout, attention_dropout)
        self.decoder.update_dropout(dropout, attention_dropout)
        self.tgt_emb.update_dropout(dropout)
