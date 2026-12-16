"""Freeze speech clips and references as ordered transcription examples.

Each frozen clip is stored as a 16 kHz mono PCM-16 WAV next to the manifest so
that every engine decodes the same bytes. Clips longer than 30 seconds are
rejected: the benchmark measures single-chunk transcription and Whisper's
window is 30 seconds.
"""

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
MAX_SECONDS = 30.0


def write_wav(path, samples):
    """Write a float waveform as a 16 kHz mono PCM-16 WAV file."""
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(SAMPLE_RATE)
        pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
        stream.writeframes(pcm.tobytes())


def decode_local(path):
    """Decode one local audio file to a 16 kHz mono float32 waveform."""
    from eole.inputters.audio_utils import load_audio

    return load_audio(str(path), sample_rate=SAMPLE_RATE)


def mono_resampled(array, rate):
    """Return the dataset waveform as float32 mono at 16 kHz."""
    if rate != SAMPLE_RATE:
        raise ValueError(f"Only {SAMPLE_RATE} Hz sources are supported, got {rate} Hz. Resample first.")
    samples = np.asarray(array, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=0) if samples.shape[0] <= samples.shape[-1] else samples.mean(axis=-1)
    return samples.reshape(-1)


def sha256_file(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def examples(rows, base):
    """Validate frozen rows and return the ordered manifest examples.

    Clip paths are stored relative to the manifest so the whole frozen
    directory can be moved; they resolve against ``base`` here.
    """
    if not rows:
        raise ValueError("Expected at least one example")
    result = []
    for index, row in enumerate(rows):
        reference = row["reference"]
        if not reference.strip():
            raise ValueError(f"Empty reference on example {index}")
        if not 0 < row["seconds"] <= MAX_SECONDS:
            raise ValueError(f"Example {index} lasts {row['seconds']:.2f}s, expected up to {MAX_SECONDS:.0f}s")
        clip = base / row["audio"]
        if not clip.is_file():
            raise ValueError(f"Missing audio file {clip}")
        result.append(
            {
                "id": index,
                "audio": row["audio"],
                "reference": reference,
                "seconds": round(float(row["seconds"]), 3),
                "sha256": row.get("sha256") or sha256_file(clip),
            }
        )
    return result


def freeze_hf(args, clips):
    """Stream a HF dataset and freeze the first usable clips."""
    from datasets import load_dataset

    limit = args.limit if args.limit is not None else 64
    dataset = load_dataset(args.dataset, args.config, split=args.split, streaming=True)
    rows, skipped = [], 0
    for sample in dataset:
        if len(rows) >= limit:
            break
        encoded = sample[args.audio_field]
        samples = mono_resampled(encoded["array"], encoded["sampling_rate"])
        seconds = samples.shape[0] / SAMPLE_RATE
        if seconds > MAX_SECONDS:
            skipped += 1
            continue
        name = f"{len(rows):05d}.wav"
        write_wav(clips / name, samples)
        rows.append(
            {
                "audio": str(Path(clips.name) / name),
                "reference": sample[args.text_field],
                "seconds": seconds,
            }
        )
    if skipped:
        print(f"Skipped {skipped} clips longer than {MAX_SECONDS:.0f}s")
    if not rows:
        raise ValueError("The dataset produced no frozen clip")
    return rows


def freeze_local(args, clips):
    """Freeze local audio files as re-encoded 16 kHz WAV clips."""
    paths_file, references_file = args.files
    paths = [line.strip() for line in paths_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    references = references_file.read_text(encoding="utf-8").splitlines()
    if not paths or len(paths) != len(references):
        raise ValueError("Expected the same nonzero number of audio files and references")
    if args.limit is not None and not 0 < args.limit <= len(paths):
        raise ValueError("Invalid subset size")
    paths, references = paths[: args.limit], references[: args.limit]
    rows = []
    for index, (path, reference) in enumerate(zip(paths, references)):
        samples = decode_local(path).numpy()
        name = f"{index:05d}.wav"
        write_wav(clips / name, samples)
        rows.append(
            {
                "audio": str(Path(clips.name) / name),
                "reference": reference,
                "seconds": samples.shape[0] / SAMPLE_RATE,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="HF dataset id to stream, e.g. google/fleurs")
    parser.add_argument("--config", help="Dataset config, e.g. en_us")
    parser.add_argument("--split", default="test")
    parser.add_argument("--audio-field", default="audio")
    parser.add_argument("--text-field", default="transcription")
    parser.add_argument(
        "--files", type=Path, nargs=2, metavar=("AUDIO", "REFERENCES"), help="Local file list and references"
    )
    parser.add_argument("--language", required=True, help="Language code passed to every engine, e.g. en")
    parser.add_argument("--limit", type=int, help="Number of clips to freeze (default 64)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.dataset) == bool(args.files):
        parser.error("Pass either --dataset or --files")
    if args.dataset and not (args.config and args.split):
        parser.error("--dataset requires --config")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    clips = args.output.parent / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    rows = freeze_hf(args, clips) if args.dataset else freeze_local(args, clips)
    manifest = dict(
        dataset=args.dataset or "local",
        language=args.language,
        task="transcribe",
        sample_rate=SAMPLE_RATE,
        examples=examples(rows, args.output.parent),
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    total = sum(row["seconds"] for row in manifest["examples"])
    print(f"Froze {len(manifest['examples'])} clips, {total:.1f}s of audio, in {args.output}")


if __name__ == "__main__":
    main()
