import json
import subprocess
from unittest.mock import Mock

import pytest

from recipes.translategemma.convert import export_decoder, text_config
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


def test_decoder_config():
    cfg = {"tie_word_embeddings": True, "rope_parameters": {"full_attention": {"rope_type": "linear", "factor": 8}}}
    from eole.models.hf_mappings import MODEL_OVERRIDES

    patch = MODEL_OVERRIDES["Gemma3ForCausalLM"]["config_from_hf"]({}, text_config(cfg), {})
    rope = patch["decoder"]["rope_config"]
    assert rope["scaling_type"] == "gemma3" and rope["scaling_factor"] == 8
    with pytest.raises(ValueError, match="tied"):
        text_config({"tie_word_embeddings": False})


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
    snapshot, decoder, out = tmp_path / "snapshot", tmp_path / "decoder", tmp_path / "out"
    decoder.mkdir()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        Gemma3ForConditionalGeneration(cfg).save_pretrained(snapshot)
    words = ["<pad>", "<eos>", "<bos>", "<unk>", "<end_of_turn>"] + [f"w{i}" for i in range(5, 128)]
    vocab = {x: i for i, x in enumerate(words)}
    specials = dict(unk_token=words[3], pad_token=words[0], bos_token=words[2], eos_token=words[1])
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token=words[3])), **specials)
    tok.save_pretrained(snapshot)
    (snapshot / "special_tokens_map.json").write_text(json.dumps(specials))
    (snapshot / "tokenizer.model").touch()
    (snapshot / "chat_template.jinja").write_text("{{ bos_token }}")
    export_decoder(snapshot, decoder)
    subprocess.run(
        [
            "eole",
            "convert",
            "HF",
            "--model_dir",
            str(decoder),
            "--output",
            str(out),
            "--dtype",
            "fp32",
            "--check-tensors",
        ],
        check=True,
    )
    rows = [[2, 6, 9, 10], [2, 11, 12]]
    ref = HFTranslator(snapshot, tok, 6, "cpu")
    engine = EoleTranslator(out, tok, 6, "cpu")
    try:
        assert engine.generate(rows) == ref.generate(rows)
        assert engine.generate(rows[:1]) == ref.generate(rows[:1])
    finally:
        engine.close()
        ref.close()
