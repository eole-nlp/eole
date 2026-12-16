"""Benchmark one resident speech engine and one batch size in a fresh process."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from benchmarks.translation.measure import digest
from benchmarks.translation.run import artifacts, device_monitor

from .engines import EoleTranscriber, HFTranscriber, CTranslate2Transcriber, VLLMTranscriber, prompt_ids
from .measure import build_normalizer, measure

ENGINES = {
    "eole": EoleTranscriber,
    "transformers": HFTranscriber,
    "ct2": CTranslate2Transcriber,
    "vllm": VLLMTranscriber,
}


def environment():
    """Extend the shared environment report with the audio toolchain."""
    from importlib.metadata import PackageNotFoundError, version

    from benchmarks.translation.run import environment as base

    report = base()
    for package in ("jiwer", "whisper-normalizer", "torchcodec"):
        try:
            report["packages"][package] = version(package)
        except PackageNotFoundError:
            pass
    return report


def load_examples(path):
    """Decode the frozen clips once and verify their recorded digests."""
    import hashlib

    from eole.inputters.audio_utils import load_audio

    manifest = json.loads(path.read_text(encoding="utf-8"))
    root = path.parent
    rows = []
    for index, row in enumerate(manifest["examples"]):
        clip = root / row["audio"]
        if not clip.is_file():
            raise ValueError(f"Missing frozen clip {clip}")
        with clip.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum != row.get("sha256"):
            raise ValueError(f"Frozen clip {clip} does not match its recorded digest")
        waveform = load_audio(str(clip), sample_rate=manifest.get("sample_rate", 16000))
        seconds = waveform.shape[0] / manifest.get("sample_rate", 16000)
        if not 0 < seconds <= 30.0:
            raise ValueError(f"Clip {index + 1} lasts {seconds:.2f}s, expected up to 30s")
        rows.append({**row, "waveform": waveform, "seconds": seconds})
    if not rows:
        raise ValueError("The frozen dataset is empty")
    return manifest, rows


def benchmark(args):
    from transformers import AutoTokenizer

    manifest, rows = load_examples(args.data)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot)
    language = args.language
    prefix = prompt_ids(tokenizer, language, args.task)
    settings = dict(
        batch_size=args.batch_size,
        limit=args.limit,
        warmups=args.warmups,
        repeats=args.repeats,
        language=language,
        task=args.task,
        normalize=args.normalize or ("whisper_en" if language == "en" else "whisper_basic"),
    )
    metadata = args.snapshot / ".cache/huggingface/download/config.json.metadata"
    revision = metadata.read_text().splitlines()[0] if metadata.is_file() else None
    spec = dict(
        model=args.model or args.snapshot.name,
        revision=revision,
        dataset=manifest["dataset"],
        examples=len(rows),
        audio_seconds=round(sum(row["seconds"] for row in rows), 3),
        data_sha256=digest(manifest["examples"]),
        prompt_sha256=digest(prefix),
        beam_size=1,
        **settings,
    )
    path = args.weights or args.snapshot
    report = dict(
        engine=args.engine,
        comparison=spec,
        environment=environment(),
        snapshot=artifacts(args.snapshot),
        weights=artifacts(path) if path != args.snapshot else None,
        peak_device_mib=None,
    )
    factory = ENGINES[args.engine]
    start = perf_counter()
    if args.engine == "eole":
        engine = factory(
            path,
            args.device,
            language,
            args.task,
            args.limit,
            batch_size=args.batch_size,
            flash=args.eole_flash,
            cpu_backend=args.cpu_backend,
            prefix=prefix,
            decode_graph=args.eole_decode_graph,
        )
        import eole

        if args.eole_decode_graph and (not eole.EOLE_TORCH_COMPILE or eole.EOLE_COMPILE_MODE not in ("0", "2")):
            engine.close()
            raise ValueError("Explicit graph requires compile mode 0 or 2")
        report["environment"]["eole_inference"] = dict(
            compile=bool(__import__("eole").EOLE_TORCH_COMPILE),
            compile_mode=__import__("eole").EOLE_COMPILE_MODE,
            flash=args.eole_flash,
            decode_graph=args.eole_decode_graph,
            cpu_backend=args.cpu_backend if args.device == "cpu" else None,
        )
    elif args.engine == "ct2":
        engine = factory(path, args.snapshot, args.device, language, args.task, args.limit)
    else:
        engine = factory(args.snapshot, args.device, language, args.task, args.limit)
    try:
        report["initialization_seconds"] = perf_counter() - start
        with device_monitor(args.device, report) as sync:
            report["measurements"] = measure(
                engine.transcribe,
                rows,
                batch_size=args.batch_size,
                limit=args.limit,
                warmups=args.warmups,
                repeats=args.repeats,
                language=language,
                normalizer=build_normalizer(spec["normalize"]),
                synchronize=sync,
            )
        if args.engine == "eole" and args.eole_decode_graph:
            runner = engine.predictor.model.decoder._decode_graph
            if runner is None or runner.failed_signatures or runner.capture_count == 0:
                raise RuntimeError("Explicit replay was requested but no successful capture was observed")
            report["environment"]["eole_inference"]["captures_including_warmup"] = runner.capture_count
    finally:
        engine.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Frozen manifest from benchmarks.audio.prepare")
    parser.add_argument("--snapshot", required=True, type=Path, help="Local HF model directory")
    parser.add_argument("--weights", type=Path, help="Converted Eole or CTranslate2 checkpoint")
    parser.add_argument("--model", help="Display name recorded in the report")
    parser.add_argument("--engine", choices=ENGINES, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--limit", type=int, default=440, help="Maximum generated tokens (Whisper caps 448 incl. prefix)"
    )
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--language", default="en", help="Spoken language")
    parser.add_argument("--task", choices=["transcribe"], default="transcribe")
    parser.add_argument("--normalize", choices=["whisper_en", "whisper_basic", "lowercase", "none"])
    parser.add_argument("--cpu-backend", choices=["native", "onednn"], default="native")
    parser.add_argument("--eole-flash", action="store_true", help="Enable FlashAttention for Eole")
    parser.add_argument("--eole-decode-graph", action="store_true", help="Request explicit Whisper replay")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.language:
        parser.error("Supply an explicit language for comparable prompts")
    if (args.engine in {"eole", "ct2"}) != bool(args.weights):
        parser.error("Supply --weights for Eole and CTranslate2 only")
    if args.engine == "vllm" and args.device != "cuda:0":
        parser.error("The vLLM engine requires CUDA")
    if args.eole_flash and (args.engine != "eole" or args.device == "cpu"):
        parser.error("--eole-flash requires Eole on CUDA")
    if args.eole_decode_graph and not args.eole_flash:
        parser.error("--eole-decode-graph requires --eole-flash")
    if args.cpu_backend != "native" and not (args.engine == "eole" and args.device == "cpu"):
        parser.error("--cpu-backend onednn requires Eole on CPU")
    if min(args.limit, args.repeats, args.batch_size) < 1 or args.warmups < 0 or args.output.exists():
        parser.error("Use positive sizes and a new output file")
    report = benchmark(args)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
