import json

from recipes.rl.gsm.score import earlier_match, predictions, select


def test_filter_first_verified_response(tmp_path):
    record = {"messages": [{"content": "question"}, {"content": "#### 4"}]}
    (tmp_path / "extra.jsonl").write_text(json.dumps(record))
    path = tmp_path / "warm-candidates.txt"
    path.write_bytes("5\rwrong\n2+2=4｟newline｠#### 4｟newline｠user: later\n4\n\n".encode())
    assert len(predictions(path)) == 4
    select(tmp_path)
    row = json.loads((tmp_path / "filtered.jsonl").read_text())
    assert row["messages"][-1]["content"] == "2+2=4\n#### 4"
    assert earlier_match(row, "2+2=4; 4/2=2\n#### 2")
    assert not earlier_match(row, "2+2=4\n#### 4")


def test_paired_includes_seed_variation():
    from recipes.rl.gsm.compare import paired

    result = paired([[1, 1], [0, 0]], [[0, 0], [1, 1]], draws=1000)
    assert result["per_seed_pp"] == [100, -100]
    assert result["question_ci95_pp"] == [0, 0]
    assert result["crossed_ci95_pp"] == [-100, 100]


def test_decision_requires_consistent_seeds_and_intervals():
    from recipes.rl.gsm.compare import supported

    diff = dict(per_seed_pp=[1, 2, 1], question_ci95_pp=[0.1, 3], crossed_ci95_pp=[0.1, 4])
    assert supported(diff)
    assert not supported(dict(diff, per_seed_pp=[1, -1, 2]))
    assert not supported(dict(diff, crossed_ci95_pp=[0, 3]))


def test_text_recipe_preserves_checkpoint_eos(tmp_path):
    import torch
    from safetensors.torch import save_file
    from recipes.rl.qwen_text import prepare_text

    (tmp_path / "config.json").write_text(json.dumps({"model": {"decoder": {}}, "training": {}}))
    for name in ("tokenizer.json", "vocab.txt"):
        (tmp_path / name).touch()
    save_file({"decoder.weight": torch.ones(1)}, tmp_path / "model.00.safetensors")
    end, chat = "<|endoftext|>", "<|im_end|>"
    for idx, (eos, pad) in enumerate([(end, chat), (chat, end)]):
        vocab = dict(specials=dict(eos_token=eos, pad_token=end))
        (tmp_path / "vocab.json").write_text(json.dumps(vocab))
        base, special = prepare_text(tmp_path, tmp_path / str(idx))
        assert (special["eos_token"], special["pad_token"]) == (eos, pad)
        assert json.loads((base / "vocab.json").read_text())["specials"] == special
        assert json.loads((base / "config.json").read_text())["decoder_start_token"] == ""
