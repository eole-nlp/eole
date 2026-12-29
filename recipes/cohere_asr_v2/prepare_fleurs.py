"""Stream FLEURS and write parallel WAV paths and plain transcripts for Eole."""

import argparse
from pathlib import Path

from benchmarks.audio.prepare import SAMPLE_RATE, mono_resampled, write_wav


def write_split(rows, output, split, limit=None):
    clips = output / split
    clips.mkdir(parents=True)
    count = skipped = 0
    with (output / f"{split}_audio_paths.txt").open("x", encoding="utf-8") as paths, (
        output / f"{split}_transcripts.txt"
    ).open("x", encoding="utf-8") as transcripts:
        for row in rows:
            text = " ".join((row["raw_transcription"] or "").splitlines()).strip()
            audio = row["audio"]
            samples = mono_resampled(audio["array"], audio["sampling_rate"])
            if not text or not 0.02 * SAMPLE_RATE <= len(samples) <= 35 * SAMPLE_RATE:
                skipped += 1
                continue
            path = clips / f"{count:06d}.wav"
            write_wav(path, samples)
            paths.write(f"{path.resolve()}\n")
            transcripts.write(f"{text}\n")
            count += 1
            if count == limit:
                break
    if not count:
        raise ValueError(f"No usable examples for {split}")
    print(f"{split}: wrote {count} clips, skipped {skipped} empty or out-of-window examples")


def main():
    from datasets import load_dataset
    from pyarrow.dataset import ParquetFragmentScanOptions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New dataset directory")
    parser.add_argument("--config", default="en_us", help="FLEURS locale, e.g. en_us or fr_fr")
    parser.add_argument("--limit", type=int, help="Maximum usable clips per split (default: all)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    # Avoid prefetching entire audio row groups, especially when stopping early at --limit.
    scan = ParquetFragmentScanOptions(pre_buffer=False, use_buffered_stream=True, buffer_size=4 << 20)
    for split, name in [("train", "train"), ("validation", "valid")]:
        rows = load_dataset(
            "google/fleurs",
            args.config,
            split=split,
            streaming=True,
            columns=["audio", "raw_transcription"],
            batch_size=min(args.limit or 32, 32),
            fragment_scan_options=scan,
        )
        write_split(rows, args.output, name, args.limit)


if __name__ == "__main__":
    main()
