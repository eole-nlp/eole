import json

import pytest

pytest.importorskip("pandas")
pytest.importorskip("scipy")


def test_paired_evaluation(tmp_path):
    from recipes.scoring.comet26.evaluate import summarize

    path = tmp_path / "kiwi.news.qe.jsonl"
    # First source has a human tie at 90 and a repeated translation.
    rows = [
        (1, "a", 90, 1, 1),
        (1, "b", 90, 1, 1),
        (1, "b", 70, 1, 0),
        (2, "c", 30, 0, 1),
        (2, "d", 20, 1, 0),
    ]
    path.write_text(
        "".join(
            json.dumps(dict(lp="en-de", doc="d", seg=i, mt=mt, gold=g, old=a, new=b)) + "\n" for i, mt, g, a, b in rows
        )
    )
    result = summarize(path, 20)
    stats = result["results"].query("lp == 'macro'").set_index("version")
    assert stats.at["old", "agreement"] == 0.25
    assert stats.at["new", "agreement"] == 1
    assert stats.at["delta", "agreement"] == 0.75
    top = result["winners"].set_index("lp").loc["macro"]
    assert top["old"] == pytest.approx(((90 + 90 + 70) / 3 + 20) / 2)
    assert top["new"] == 60
    assert top["sources"] == 2
    assert result["results"].equals(summarize(path, 20)["results"])


def test_metricx_macro_weights_directions_equally(tmp_path):
    from recipes.scoring.comet26.evaluate import summarize

    path = tmp_path / "metricx.software.ref.jsonl"
    rows = [
        dict(lp=lp, doc="d", seg=i, mt=str(gold), gold=gold, quality=sign * gold)
        for lp, sign, n in [("en-de", 1, 2), ("en-ru", -1, 1)]
        for i in range(n)
        for gold in [10, 90]
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    stats = summarize(path, 0)["metricx-ref"].set_index("lp")
    assert stats.at["macro", "agreement"] == 0.5
    assert stats.at["macro", "winner"] == 50
    assert stats.at["macro", "n"] == 6
