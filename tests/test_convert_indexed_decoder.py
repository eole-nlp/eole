import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from eole.bin.convert.convert_HF import build_shards, check_conversion_equality
from eole.models.hf_checkpoint import HuggingfaceFiles
from eole.models.hf_config import build_config_dict
from eole.config.models import TransformerLMModelConfig


@pytest.mark.parametrize("quantized", [False, True])
def test_convert_gated_residual_indexed_decoder(tmp_path, quantized):
    text = dict(
        eos_token_id=1,
        num_hidden_layers=2,
        hidden_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        hc_count=2,
        hc_lowrank=4,
        indexer_compress_ratio=2,
        indexer_budget=4,
        indexer_n_heads=2,
        indexer_head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[1],
        ngram_size=3,
        heads_per_ngram=1,
        ple_embed_dim=8,
        split_ngram_parts=2,
        ple_conv_kernel_size=2,
        vocab_size=16,
    )
    config = {"architectures": ["Qwen4MoeForConditionalGeneration"], "text_config": text}
    prefix = "model.language_model."
    experts = prefix + "layers.0.mlp.experts"
    table = prefix + "layers.0.ple.ple_embedding.ngram_embedding"
    table_dtype = torch.float8_e4m3fn if quantized else torch.bfloat16
    keys = {
        prefix + "embed_tokens.weight": torch.rand(16, 16),
        "lm_head.weight": torch.rand(16, 16),
        prefix + "hyper_connection_mixer.hc_norm.weight": torch.rand(32),
        table + ".shard_0.weight": torch.rand(3, 4).to(table_dtype),
        table + ".shard_1.weight": torch.rand(3, 4).to(table_dtype),
        prefix + "layers.0.ple.ple_embedding.layer_multipliers": torch.tensor([1, 3, 5]),
        prefix + "layers.1.self_attn.indexer.index_qk_proj.weight": torch.rand(24, 16),
    }
    if quantized:
        text["mtp_num_hidden_layers"] = 1
        keys["mtp.fc_hidden.weight"] = torch.rand(16, 16)
        keys["mtp.layers.0.self_attn.q_proj.weight"] = torch.rand(16, 16)
        nvfp4 = {"type": "float", "num_bits": 4, "group_size": 16, "dynamic": False}
        config["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {experts: {"quant_algo": "NVFP4"}, table: {"quant_algo": "FP8"}},
            "config_groups": {
                "group_0": {"weights": nvfp4, "input_activations": nvfp4, "targets": [experts]},
                "group_1": {"weights": {"type": "float", "num_bits": 8}, "targets": [table]},
            },
        }
        projection = experts + ".0.gate_proj"
        keys.update(
            {
                projection + ".weight": torch.randint(0, 256, (16, 8), dtype=torch.uint8),
                projection + ".weight_scale": torch.ones(16, 1).to(torch.float8_e4m3fn),
                projection + ".weight_scale_2": torch.tensor(0.5),
                projection + ".input_scale": torch.tensor(0.25),
                table + ".weight_scale": torch.tensor(0.125),
            }
        )
    else:
        keys[experts + ".gate_up_proj"] = torch.rand(2, 32, 16)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    source = tmp_path / "source.safetensors"
    save_file(keys, source)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {key: source.name for key in keys}}))
    hf = HuggingfaceFiles(str(tmp_path), None, str(config_path), None, wmap_path=str(index))

    model, training, params = build_config_dict(hf)
    assert TransformerLMModelConfig(**model).decoder.ngram_embedding.layers == [0]
    assert not model["decoder"].get("num_mtp_heads")
    args = SimpleNamespace(nshards=2, dtype="bf16", output=str(tmp_path))
    source_keys, converted, details = build_shards(model, hf, args, params)
    assert source_keys - converted == {key for key in keys if key.startswith("mtp.")}
    assert not check_conversion_equality(hf, details, torch.bfloat16)
    shard = load_file(tmp_path / "model.00.safetensors")
    ngram = "decoder.transformer_layers.0.ngram_embedding"
    mlp = "decoder.transformer_layers.0.mlp.experts"
    assert shard[ngram + ".table.1.weight"].dtype == table_dtype
    if quantized:
        assert training["quant_layers"] == [mlp + ".0.gate_up_proj"]
        assert shard[ngram + ".table_scale"].item() == 0.125
        assert shard[mlp + ".0.gate_up_proj.weight_global_scale"].item() == 2.0
    else:
        assert torch.equal(shard[mlp + ".1.up_proj.weight"], keys[experts + ".gate_up_proj"][1, 16:].bfloat16())


@pytest.mark.parametrize(
    "graph,mapped",
    [
        (False, False),
        pytest.param(
            True,
            False,
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="requires BF16 CUDA"
                ),
            ],
        ),
        pytest.param(
            True,
            True,
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not torch.cuda.is_available() or torch.version.cuda is None or not torch.cuda.is_bf16_supported(),
                    reason="requires NVIDIA BF16 CUDA",
                ),
            ],
        ),
    ],
)
@torch.inference_mode()
def test_indexed_decoder_agrees_across_prefill_and_decode_boundaries(graph, mapped):
    from eole.config.models import TransformerDecoderConfig
    from eole.constants import PositionEncodingType
    from eole.decoders.transformer import TransformerDecoder

    torch.manual_seed(7)
    config = TransformerDecoderConfig(
        layers=2,
        hidden_size=16,
        transformer_ff=32,
        heads=2,
        heads_kv=1,
        head_dim=8,
        position_encoding_type=PositionEncodingType.Rotary,
        rope_config={"rotary_dim": 4},
        layer_norm="gemma-rms",
        q_gating=True,
        query_norm=True,
        key_norm=True,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_output_gate="sigmoid",
        gated_residual={"streams": 2, "rank": 4},
        indexed_attention={"group_size": 4, "token_budget": 4, "heads": 2, "head_dim": 8},
        ngram_embedding={
            "layers": [0, 1],
            "order": 3,
            "heads_per_order": 1,
            "embedding_dim": 8,
            "shards": 2,
            "conv_kernel_size": 2,
            "eos_id": 1,
        },
    )
    decoder = TransformerDecoder(
        config,
        SimpleNamespace(
            dropout=[0.0],
            context_length=24,
            dynamic_shapes=False,
            extended_decode_cuda_graph=None,
            gpu_ranks=[0] if graph else [],
        ),
    ).eval()
    assert decoder.extended_decode_cuda_graph is graph
    for parameter in decoder.parameters():
        parameter.uniform_(-0.2, 0.2)
    ngrams = [layer.ngram_embedding for layer in decoder.transformer_layers]
    for index, ngram in enumerate(ngrams):
        ngram.layer_multipliers.copy_(torch.tensor([5, 7, 11]) + index * 2)
        ngram.ngram_heads_vocab_sizes.copy_(torch.tensor([7, 11]))
        ngram.ngram_heads_offsets.copy_(torch.tensor([0, 7]))
        ngram.table_scale.fill_(0.125 * (index + 1))
        for shard in ngram.table:
            weight = torch.rand(9, shard.width).to(torch.float8_e4m3fn)
            shard.load_checkpoint_tensor("weight", weight)
    device = "cuda" if graph else "cpu"
    dtype = torch.bfloat16 if graph else torch.float32
    decoder.to(device=device, dtype=dtype)
    assert all(
        shard.weight.dtype == torch.float8_e4m3fn and shard.weight.device.type == "cpu"
        for ngram in ngrams
        for shard in ngram.table
    )

    if mapped:
        # Exercise one mapped and one staged layer, including the eager transition.
        ngrams[0].prepare_mapped_lookup(torch.device(device))
        assert all(w.device.type == "cpu" and w.is_pinned() for w in ngrams[0]._mapped_weights)

    ids = torch.tensor([[2, 3, 5, 1, 4, 5, 6, 8, 3, 1, 2, 7, 3, 8, 2, 4, 1, 6, 5]], device=device)
    emb = torch.rand(1, ids.size(1), config.hidden_size, device=device, dtype=dtype)
    pad = torch.zeros(1, 1, ids.size(1), dtype=torch.bool, device=device)

    def decode(use_graph):
        decoder.extended_decode_cuda_graph = use_graph
        decoder._init_cache(emb[:, :9], pad[:, :, :9])
        prefix_ids = ids[:, :9]
        prefix, _ = decoder(emb[:, :9], src_ids=prefix_ids, tgt_pad_mask=pad[:, :, :9], step=0)
        suffix = []
        for i in range(9, ids.size(1)):
            # An eager call in the middle exercises restoring the pooled index and tail.
            result, _ = decoder(
                emb[:, i : i + 1],
                src_ids=ids[:, i : i + 1],
                tgt_pad_mask=pad[:, :, i : i + 1],
                step=None if i == 14 else i,
            )
            suffix.append(result.clone())
        output = torch.cat([prefix, *suffix], dim=1)
        if use_graph:
            assert decoder._extended_graph.graph is not None
        decoder._disable_cache()
        return output

    decoder.prefill_chunk_size = 3
    if graph:
        expected = decode(False)
        projection = torch.randn(config.hidden_size, 23, device=device, dtype=dtype)
        for _ in range(2):
            actual = decode(True)
            torch.testing.assert_close(actual @ projection, expected @ projection, atol=0.025, rtol=0.025)
    else:
        expected, _ = decoder(emb, src_ids=ids, tgt_pad_mask=pad)
        torch.testing.assert_close(decode(False), expected, atol=3e-5, rtol=3e-5)
    assert all(ngram.token_history is None for ngram in ngrams)
    assert decoder.transformer_layers[1].self_attn.indexer.pooled_keys is None


@torch.inference_mode()
def test_compact_indexed_positions_match_dense_mask():
    from eole.modules.attention.indexed_attention import GroupedKeyIndexer

    config = SimpleNamespace(group_size=4, token_budget=8, heads=2, head_dim=8)
    indexer = GroupedKeyIndexer(config, 16, "gemma-rms", 1e-6, False)
    capacity = 11
    rope = torch.cat((torch.ones(1, 4), torch.zeros(1, 4)), dim=-1)
    indexer.prepare_fixed_cache(capacity, rope, dtype=torch.float32)
    for position in range(capacity):
        pos = torch.tensor([position])
        hidden = torch.randn(1, 1, 16)
        mask, _ = indexer.forward_fixed(hidden, rope, pos, capacity)
        _, gather = indexer.forward_fixed(hidden, rope, pos, capacity, compact=True)
        expected = (mask[0, 0] & (torch.arange(capacity) <= position)).nonzero().flatten()
        actual = gather[(gather < capacity) & (gather <= position)]
        torch.testing.assert_close(actual.sort().values, expected)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]
        ),
    ],
)
@torch.inference_mode()
def test_ngram_moves_only_gathered_rows(device):
    from eole.config.models import NgramEmbeddingConfig
    from eole.modules.ngram_embedding import NgramEmbedding

    config = NgramEmbeddingConfig(
        layers=[0], order=2, heads_per_order=1, embedding_dim=4, shards=2, conv_kernel_size=2, eos_id=0
    )
    module = NgramEmbedding(config, 4, 2, 1e-6)
    for index, shard in enumerate(module.table):
        values = torch.arange(index * 8, index * 8 + 8, dtype=torch.float32).reshape(2, 4)
        shard.load_checkpoint_tensor("weight", values.to(torch.float8_e4m3fn))
    module.table_scale.fill_(0.251)
    module.to(device=device, dtype=torch.bfloat16)
    assert module.table_scale.dtype == torch.float32
    assert module.table_scale.device.type == device
    assert all(shard.weight.device.type == "cpu" for shard in module.table)
    actual = module._lookup(torch.tensor([[[3], [0], [1]]], device=device))
    expected = torch.tensor([[[12, 13, 14, 15], [0, 1, 2, 3], [4, 5, 6, 7]]], device=device).float() * 0.251
    torch.testing.assert_close(actual, expected)


def test_decoder_config_rejects_misconfigured_extras():
    """Silent no-ops are worse than an error: bad indices used to build nothing."""
    from eole.config.models import TransformerDecoderConfig
    from eole.constants import PositionEncodingType

    base = dict(
        layers=3,
        hidden_size=16,
        transformer_ff=32,
        heads=2,
        heads_kv=1,
        head_dim=8,
        position_encoding_type=PositionEncodingType.Rotary,
    )
    ngram = dict(order=3, heads_per_order=1, embedding_dim=8, shards=2, conv_kernel_size=2, eos_id=1)
    TransformerDecoderConfig(**base, ngram_embedding={**ngram, "layers": [0, 2]})
    for layers in ([], [0, 3], [2, 2]):
        with pytest.raises(ValueError):
            TransformerDecoderConfig(**base, ngram_embedding={**ngram, "layers": layers})
    indexed = dict(token_budget=4, heads=2, head_dim=8)
    TransformerDecoderConfig(**base, indexed_attention={**indexed, "group_size": 4})
    with pytest.raises(ValueError):
        TransformerDecoderConfig(**base, indexed_attention={**indexed, "group_size": 8})
