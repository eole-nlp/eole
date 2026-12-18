"""Freeze aligned UTF-8 lines or a SacreBLEU test set as ordered translation examples."""

import argparse
import json
from pathlib import Path


def examples(source, reference, limit=None):
    if not source or len(source) != len(reference):
        raise ValueError("Expected the same nonzero number of source and reference lines")
    if limit is not None and not 0 < limit <= len(source):
        raise ValueError("Invalid subset size")
    rows = []
    for index, (text, ref) in enumerate(zip(source[:limit], reference[:limit])):
        if not text.strip() or not ref.strip():
            raise ValueError(f"Empty source or reference on line {index + 1}")
        rows.append({"id": index, "source": text, "reference": ref})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Source language code")
    parser.add_argument("--target", required=True, help="Target language code")
    parser.add_argument("--dataset", required=True, help="SacreBLEU test set or local corpus label")
    parser.add_argument("--files", type=Path, nargs=2, metavar=("SRC", "REF"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.files:
        src, ref = args.files
    else:
        from sacrebleu import get_reference_files, get_source_file

        pair = f"{args.source}-{args.target}"
        src = Path(get_source_file(args.dataset, pair))
        (ref,) = map(Path, get_reference_files(args.dataset, pair))
    data = examples(
        src.read_text(encoding="utf-8").splitlines(), ref.read_text(encoding="utf-8").splitlines(), args.limit
    )
    payload = dict(dataset=args.dataset, source=args.source, target=args.target, examples=data)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
