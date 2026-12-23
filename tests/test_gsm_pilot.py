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
