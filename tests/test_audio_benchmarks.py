import json
from unittest.mock import Mock

import pytest

from benchmarks.audio.measure import digest, measure
from benchmarks.audio.prepare import MAX_SECONDS, examples, mono_resampled, write_wav
from benchmarks.audio.report import render
from benchmarks.audio.run import load_examples


def freeze(tmp_path, references, seconds=1.0):
    clips = tmp_path / "clips"
    clips.mkdir(exist_ok=True)
    rows = []
    for index, reference in enumerate(references):
        name = f"clips/{index:05d}.wav"
        write_wav(tmp_path / name, [0.1] * 16000)
        rows.append({"audio": name, "reference": reference, "seconds": seconds})
    return examples(rows, tmp_path)


def test_freeze_examples(tmp_path):
    rows = freeze(tmp_path, ["Hello", "World"])
    assert [row["id"] for row in rows] == [0, 1]
    assert all(row["sha256"] for row in rows)
    for references in ([], [" "]):
        with pytest.raises(ValueError):
            freeze(tmp_path, references)
    with pytest.raises(ValueError):
        freeze(tmp_path, ["x"], seconds=MAX_SECONDS + 1)
    with pytest.raises(ValueError):
        examples([{"audio": "clips/missing.wav", "reference": "x", "seconds": 1.0}], tmp_path)


def test_mono_resampled_rejects_other_rates():
    import numpy as np

    with pytest.raises(ValueError):
        mono_resampled(np.zeros(16, dtype=np.float32), 8000)
    assert mono_resampled([0.5, -0.5], 16000).shape == (2,)


def run_measure(
    transcribe, *, references, seconds, batch_size=1, limit=8, warmups=0, repeats=1, language="en", sync=None
):
    rows = [
        {"reference": reference, "seconds": second, "waveform": index}
        for index, (reference, second) in enumerate(zip(references, seconds))
    ]
    return measure(
        transcribe,
        rows,
        batch_size=batch_size,
        limit=limit,
        warmups=warmups,
        repeats=repeats,
        language=language,
        normalizer=None,
        synchronize=sync or Mock(),
    )


def test_batch_timing_and_rtfx(monkeypatch):
    clock = iter([0, 100, 100, 101, 101, 103, 103, 104, 104, 106])
    # timed() is shared with the translation benchmark and reads its own clock.
    monkeypatch.setattr("benchmarks.translation.measure.perf_counter", lambda: next(clock))
    sync = Mock()
    result = run_measure(
        lambda rows: [("This is clip one", 4) for _ in rows],
        references=["This is clip one", "This is clip two"],
        seconds=[2.0, 3.0],
        warmups=1,
        repeats=2,
        sync=sync,
    )
    assert sync.call_count == 10
    assert result["warmup_seconds"] == [100]
    assert result["runs"][0]["batch_seconds"] == [1, 2]
    assert result["median_files_s"] == pytest.approx(2 / 3)
    assert result["median_rtfx"] == pytest.approx(5 / 3)
    transcript = next(iter(result["transcripts"].values()))
    assert transcript["empty"] == 0
    assert transcript["capped"] == 0
    assert transcript["wer"] == pytest.approx(100 / 8)  # one substitution of eight words


def test_perfect_transcript_scores_zero_wer():
    def transcribe(rows):
        return [(f"This is clip {['one', 'two'][rows[0]]}", 3) for _ in rows]

    result = run_measure(
        transcribe,
        references=["This is clip one", "This is clip two"],
        seconds=[1.0, 1.0],
    )
    transcript = next(iter(result["transcripts"].values()))
    assert transcript["wer"] == pytest.approx(0)
    assert transcript["counts_available"] is True


def test_missing_counts_report_no_cap_column_data():
    result = run_measure(
        lambda rows: [("text", None) for _ in rows],
        references=["text", "text"],
        seconds=[1.0, 1.0],
    )
    transcript = next(iter(result["transcripts"].values()))
    assert transcript["counts_available"] is False
    assert transcript["capped"] == 0


def test_empty_and_capped_outputs():
    result = run_measure(
        lambda rows: [("", 8) for _ in rows],
        references=["text", "text"],
        seconds=[1.0, 1.0],
    )
    transcript = next(iter(result["transcripts"].values()))
    assert transcript["empty"] == 2
    assert transcript["capped"] == 2


@pytest.mark.parametrize("transcribe", [lambda rows: [], lambda rows: [("x", 1)] * (len(rows) + 1)])
def test_bad_engine_output(transcribe):
    with pytest.raises(ValueError):
        run_measure(transcribe, references=["a", "b"], seconds=[1.0, 1.0])


def test_cjk_scores_cer():
    result = run_measure(
        lambda rows: [("こんにちわ", 2) for _ in rows],
        references=["こんにちは"],
        seconds=[1.0],
        language="ja",
    )
    transcript = next(iter(result["transcripts"].values()))
    assert "cer" in transcript and "wer" in transcript
    assert transcript["cer"] == pytest.approx(20.0)


def report(engine="eole", texts=None, **spec):
    values = dict(
        dataset="fleurs",
        language="en",
        task="transcribe",
        model="openai/whisper-small",
        device="cuda:0",
        precision="bfloat16",
        examples=2,
        audio_seconds=5.0,
        batch_size=1,
        limit=8,
        warmups=1,
        repeats=2,
        normalize="whisper_en",
        beam_size=1,
        data_sha256="a",
        prompt_sha256="b",
        revision=None,
    )
    values.update(spec)
    texts = texts or ["Hello", "World"]
    transcript = dict(texts=texts, empty=0, capped=0, counts_available=True, wer=1.0)
    measurements = dict(
        warmup_seconds=[1.0],
        runs=[
            dict(
                batch_seconds=[1.0],
                seconds=1.0,
                transcripts_sha256=digest(texts),
                audio_seconds=5.0,
                rtfx=5.0,
                files_s=2.0,
            )
        ],
        transcripts={digest(texts): transcript},
        median_rtfx=5.0,
        median_files_s=2.0,
        batch_p50_ms=1000.0,
        batch_p95_ms=1000.0,
    )
    return dict(engine=engine, comparison=values, measurements=measurements, peak_device_mib=1000)


def test_render_table_and_guards():
    text = render([report("eole")])
    assert "| eole | 5.00 | 2.00 | 1000.0 | 1000.0 | 1000 | 1.00 | 0 | 0 |" in text
    assert "fleurs (en → text" in text
    with pytest.raises(ValueError):
        render([])
    with pytest.raises(ValueError, match="Incompatible"):
        render([report("eole"), report("transformers", model="other")])
    with pytest.raises(ValueError, match="Duplicate"):
        render([report("eole"), report("eole")])
    unstable = report("eole")
    unstable["measurements"]["transcripts"][digest(["different"])] = dict(texts=["different"], wer=2.0)
    with pytest.raises(ValueError, match="different transcripts"):
        render([unstable])


def test_load_examples_verifies_digests(tmp_path):
    manifest = dict(
        dataset="local",
        language="en",
        task="transcribe",
        sample_rate=16000,
        examples=freeze(tmp_path, ["Hello"]),
    )
    data = tmp_path / "data.json"
    data.write_text(json.dumps(manifest), encoding="utf-8")
    loaded, rows = load_examples(data)
    assert loaded["dataset"] == "local"
    assert len(rows) == 1 and rows[0]["waveform"].shape[0] == 16000
    (tmp_path / "clips" / "00000.wav").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="does not match"):
        load_examples(data)


def test_eole_validates_emitted_prompt_and_excludes_eos():
    import torch
    from benchmarks.audio.engines import EoleTranscriber

    adapter = object.__new__(EoleTranscriber)
    adapter.prefix = [1, 2, 3, 4]
    p = adapter.predictor = Mock(chunk_samples=8, n_frames=4, _tgt_eos_idx=[9])
    p.model = torch.nn.Linear(1, 1)
    p._mel_transform = lambda x: x.unsqueeze(1).abs()
    p._decode_token_ids = lambda tokens: str(tokens)
    ids = torch.tensor([2, 3, 4, 5, 6, 9, 9])
    p.predict_batch.return_value = {"predictions": [[ids]]}
    assert adapter.transcribe([torch.ones(5)]) == [("[5, 6]", 2)]
    ids[2] = 7
    with pytest.raises(ValueError, match="forced Whisper prefix"):
        adapter.transcribe([torch.ones(5)])
