import json
import subprocess
from unittest.mock import Mock

import pytest

from recipes.translategemma.translate import EoleTranslator, HFTranslator, continuation, first_difference, prompt_ids


def test_language_template():
    tok = Mock(bos_token_id=2)
    tok.apply_chat_template.return_value = "<bos>prompt\n"
    tok.encode.return_value = [2, 44]
    assert prompt_ids(tok, "de", "fr", "Morgen") == [2, 44]
    tok.encode.assert_called_once_with("<bos>prompt\n", add_special_tokens=False)
    tok.apply_chat_template.assert_called_once_with(
        [
            {
                "role": "user",
                "content": [{"type": "text", "source_lang_code": "de", "target_lang_code": "fr", "text": "Morgen"}],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    tok.encode.return_value = [2, 2, 44]
    with pytest.raises(ValueError, match="BOS"):
        prompt_ids(tok, "de", "fr", "Morgen")


def test_stopping_and_parity():
    assert continuation([4, 5, 107, 0], [1, 107]) == [4, 5]
    assert continuation([1], [1, 107]) == []
    assert first_difference([3], [3]) is None
    assert first_difference([3], [3, 5]) == 1
    assert first_difference([3, 4], [3, 5]) == 1


@pytest.mark.parametrize("prefix", ["vision_tower.", "vision_tower.vision_model."])
def test_gemma3_vision_layout(tmp_path, prefix):
    from eole.models.hf_checkpoint import HuggingfaceFiles
    from eole.models.hf_mappings import KEY_MAPS, global_weights

    config = tmp_path / "config.json"
    config.write_text(json.dumps({"architectures": ["Gemma3ForConditionalGeneration"]}))
    index = tmp_path / "model.safetensors.index.json"
    patch = prefix + "embeddings.patch_embedding.weight"
    index.write_text(json.dumps({"weight_map": {patch: "vision.safetensors"}}))
    hf = HuggingfaceFiles(str(tmp_path), "", str(config), "", wmap_path=str(index))
    hf.source_keys = Mock(wraps=hf.source_keys)
    assert hf.encoder_layer_prefix == prefix + "encoder.layers."
    weights = dict(global_weights(hf, {}))
    assert weights["encoder.patch_conv.weight"] == patch
    assert weights["encoder.post_layernorm.bias"] == prefix + "post_layernorm.bias"
    assert weights["decoder_layer_prefix"] == "language_model.model.layers."
    hf.source_keys.assert_called_once_with()
    assert KEY_MAPS[hf.arch]["encoder_layer_prefix"] == "vision_tower.vision_model.encoder.layers."


def test_tiny_gemma_conversion_and_generation(tmp_path, monkeypatch):
    """Optional offline integration test with mixed prompt lengths and a global attention layer."""
    pytest.importorskip("transformers", minversion="5.25")
    import torch
    from tokenizers import Tokenizer, models
    from transformers import (
        Gemma3Config,
        Gemma3TextConfig,
        Gemma3ForConditionalGeneration,
        SiglipVisionConfig,
        PreTrainedTokenizerFast,
    )

    monkeypatch.setenv("EOLE_TORCH_COMPILE", "0")
    monkeypatch.setenv("MODEL_PATH", "")
    vision = SiglipVisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, image_size=16, patch_size=4
    )
    text = Gemma3TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        query_pre_attn_scalar=16,
        sliding_window=1024,
        max_position_embeddings=4096,
    )
    cfg = Gemma3Config(text_config=text, vision_config=vision, image_token_index=124, mm_tokens_per_image=4)
    snapshot, out = tmp_path / "snapshot", tmp_path / "out"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        Gemma3ForConditionalGeneration(cfg).save_pretrained(snapshot)
    # The original TranslateGemma snapshot relies on Gemma 3's tying default.
    config_path = snapshot / "config.json"
    saved = json.loads(config_path.read_text())
    saved.pop("tie_word_embeddings", None)
    saved["text_config"].pop("tie_word_embeddings", None)
    config_path.write_text(json.dumps(saved))
    words = ["<pad>", "<eos>", "<bos>", "<unk>", "<end_of_turn>"] + [f"w{i}" for i in range(5, 128)]
    vocab = {x: i for i, x in enumerate(words)}
    specials = dict(unk_token=words[3], pad_token=words[0], bos_token=words[2], eos_token=words[1])
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token=words[3])), **specials)
    tok.save_pretrained(snapshot)
    (snapshot / "special_tokens_map.json").write_text(json.dumps(specials))
    (snapshot / "tokenizer.model").touch()
    (snapshot / "chat_template.jinja").write_text("{{ bos_token }}")
    subprocess.run(
        [
            "eole",
            "convert",
            "HF",
            "--model_dir",
            str(snapshot),
            "--output",
            str(out),
            "--dtype",
            "fp32",
            "--check-tensors",
        ],
        check=True,
    )
    # Exercise the native multimodal mapping, including the text decoder.
    converted = json.loads((out / "config.json").read_text())
    assert converted["model"]["adapter"] == "gemma3"
    assert converted["model"]["share_decoder_embeddings"]
    rows = [[2, 6, 9, 10], [2, 11, 12]]
    ref = HFTranslator(snapshot, tok, 6, "cpu")
    engine = EoleTranslator(out, tok, 6, "cpu")
    try:
        assert engine.generate(rows) == ref.generate(rows)
        assert engine.generate(rows[:1]) == ref.generate(rows[:1])
    finally:
        engine.close()
        ref.close()
