"""Prepare source-disjoint WMT23–26 data for the Eole COMET training recipe."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
from math import isclose
from pathlib import Path
import random
import shutil
from statistics import mean, pstdev
import tempfile
import unicodedata

import numpy as np


PROTOCOLS = {"da-sqm", "esa", "esa-merged", "mqm"}


def read_text(path, field):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line)[field] if path.suffix == ".jsonl" else line.rstrip() for line in stream]


def fingerprint(text):
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def usable(text):
    return isinstance(text, str) and bool(text.strip()) and text != "[No translation supplied]"


def archive_rows(root, year, protocols=PROTOCOLS):
    base = root / year
    scores = sorted((base / "human-scores").glob("*.seg.score"))
    if not scores:
        raise ValueError(f"No segment annotations under {base}")
    for path in scores:
        lp, protocol, _, _ = path.name.rsplit(".", 3)
        if protocol not in protocols:
            continue
        (source_file,) = sorted((base / "sources").glob(f"{lp}.*"))
        src = read_text(source_file, "source")
        docs = [
            line.split(maxsplit=1)
            for line in (base / "documents" / f"{lp}.docs").read_text(encoding="utf-8").splitlines()
        ]
        if len(src) != len(docs):
            raise ValueError(f"Source/document length mismatch in {path}")
        refs = {p.name.split(".")[-2] for p in (base / "references").glob(f"{lp}.*.*")}
        gold = defaultdict(list)
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                system, score = line.split()
                gold[system].append(None if score == "None" else float(score))
        for system, values in sorted(gold.items()):
            if (
                system in refs
                or system.startswith(("Human-", "Human_", "ref_"))
                or system in {"synthetic_ref", "posteditA"}
            ):
                continue
            if all(score is None for score in values):
                continue
            files = [
                p for suffix in (".txt", ".jsonl") if (p := base / "system-outputs" / lp / (system + suffix)).is_file()
            ]
            if len(files) != 1:
                raise ValueError(f"Expected one output for {year}/{lp}/{system}: {files}")
            mt = read_text(files[0], "hypothesis")
            if len(src) != len(mt) or len(src) != len(values):
                raise ValueError(f"Source/output/score length mismatch in {path}: {system}")
            for idx, (source, hypothesis, score) in enumerate(zip(src, mt, values)):
                if score is None or not math.isfinite(score) or not usable(source) or not usable(hypothesis):
                    continue
                domain, doc = docs[idx]
                yield dict(
                    year=year,
                    lp=lp,
                    protocol=protocol,
                    domain=domain,
                    doc=doc,
                    segment=idx,
                    system=system,
                    src=source,
                    mt=hypothesis,
                    gold=score,
                )


def write_rows(path, rows):
    counts = Counter()
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            counts[(row["year"], row["lp"], row["protocol"])] += 1
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {" / ".join(key): value for key, value in sorted(counts.items())}


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def export_rows(official, filtered):
    evidence, targets, invalid = official.extract_item_system_evidence(filtered)
    if invalid:
        raise ValueError(f"Unexpected non-displayed annotations after filtering: {invalid}")
    sources = {}
    for direction, lines in filtered.items():
        direction = official.normalise_direction(direction)
        for line in lines:
            for item in line["item"]:
                domain, doc, segment = official.split_item_id(item["item_id"])
                if domain.startswith(("speech", "social")) or not usable(item.get("src")):
                    continue
                key = direction, f"{domain}_###_{doc}", segment
                if sources.setdefault(key, item["src"]) != item["src"]:
                    raise ValueError(f"Conflicting source text for {key}")
    for key, values in sorted(evidence.items()):
        lp, doc, segment, system = key
        source = sources.get((lp, doc, segment))
        if source is None or not usable(targets[key]) or system in official.HUMAN_MODEL_TO_REFERENCE_KEY:
            continue
        yield dict(
            year="wmt26",
            lp=lp,
            protocol="cesa",
            domain=doc.split("_###_")[0],
            doc=doc,
            segment=segment,
            system=system,
            src=source,
            mt=targets[key],
            gold=values["score"],
            n_annotations=int(values["n_annotations"]),
        )


def import_wmt26(repo, annotations, output):
    script = repo / "humeval" / "07-build_synthetic_references.py"
    spec = importlib.util.spec_from_file_location("wmt26_humeval", script)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    with annotations.open(encoding="utf-8") as stream:
        raw = json.load(stream)
    raw = {direction: lines for direction, lines in raw.items() if isinstance(lines, list)}
    content = official.apply_resets_and_remove_noncontent(raw)
    screen_valid, _ = official.remove_non_displayed_annotations(content)
    filtered, _, _ = official.remove_low_reliability_users(screen_valid)
    rows = write_rows(output, export_rows(official, filtered))
    if not rows:
        raise ValueError("No text-only cESA rows exported")
    print(json.dumps(rows, indent=2))


def prepare_archive(archive, output, external_test):
    output.mkdir(parents=True, exist_ok=False)
    train = list(archive_rows(archive, "wmt23")) + list(archive_rows(archive, "wmt24"))
    heldout = {"dev": list(archive_rows(archive, "wmt25"))}
    if external_test:
        heldout["test"] = read_rows(external_test)
        test_sources = {fingerprint(row["src"]) for row in heldout["test"]}
        heldout["dev"] = [row for row in heldout["dev"] if fingerprint(row["src"]) not in test_sources]
    heldout_sources = {fingerprint(row["src"]) for rows in heldout.values() for row in rows}
    cleaned = [row for row in train if fingerprint(row["src"]) not in heldout_sources]
    report = {
        "removed_train_source_overlap": len(train) - len(cleaned),
        "train": write_rows(output / "train.jsonl", cleaned),
    }
    for name, rows in heldout.items():
        report[name] = write_rows(output / f"{name}.jsonl", rows)
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: sum(value.values()) if isinstance(value, dict) else value for key, value in report.items()}))


def cohort(row):
    return row["year"], row["lp"], row["protocol"]


def sample_dev(dev, output, fraction=0.20, seed=42):
    if not 0 < fraction <= 1:
        raise ValueError("--fraction must be in (0, 1]")
    rows = read_rows(dev)
    docs = defaultdict(set)
    for row in rows:
        docs[cohort(row)].add(row["doc"])
    selected = {}
    for key, names in docs.items():
        order = sorted(names, key=lambda doc: hashlib.sha256(repr((seed, *key, doc)).encode()).digest())
        selected[key] = set(order[: math.ceil(len(order) * fraction)])
    counts = write_rows(output, (row for row in rows if row["doc"] in selected[cohort(row)]))
    print(sum(counts.values()), "rows across", len(counts), "strata")


def group(row):
    return f"{row['year']}/{row['protocol']}"


def read(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prepare_replay(data, output):
    train = [row for row in read(data / "train.jsonl") if row["domain"] != "canary"]
    pools = defaultdict(list)
    for row in train:
        pools[group(row)].append(row["gold"])
    stats = {
        key: {"n": len(values), "mean": mean(values), "std": pstdev(values)} for key, values in sorted(pools.items())
    }
    anchor = stats["wmt23/da-sqm"]
    validation = {"esa-merged": "wmt24/esa", "mqm": "wmt24/mqm"}
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"anchor": "wmt23/da-sqm", "training_statistics": stats, "validation_mapping": validation, "splits": {}}
    for split in ("train", "dev-scaled"):
        rows = train if split == "train" else read(data / (split + ".jsonl"))
        counts = defaultdict(lambda: {"rows": 0, "clipped_low": 0, "clipped_high": 0})
        with (output / (split + ".jsonl")).open("w", encoding="utf-8") as stream:
            for row in rows:
                key = group(row) if split == "train" else validation[row["protocol"]]
                if key == "wmt23/da-sqm":
                    score = row["gold"] / 100
                else:
                    source = stats[key]
                    z = (row["gold"] - source["mean"]) / source["std"]
                    score = (anchor["mean"] + z * anchor["std"]) / 100
                counts[group(row)]["rows"] += 1
                counts[group(row)]["clipped_low"] += score < 0
                counts[group(row)]["clipped_high"] += score > 1
                row["target"] = max(0.0, min(1.0, score))
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["splits"][split] = counts
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def grouped_sample(rows, count, rng, previous):
    groups = defaultdict(list)
    selected = []
    for row in rows:
        key = (row["year"], row["lp"], row["protocol"], row["doc"], row["segment"], row["src"])
        identity = (*key, row["system"], row["mt"])
        if identity in previous:
            selected.append(row)
        else:
            groups[key].append(row)
    keys = list(groups)
    rng.shuffle(keys)
    for key in keys:
        room = count - len(selected)
        group = groups[key]
        selected.extend(rng.sample(group, min(len(group), 4, room)))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} eligible rows for a {count}-row sample")
    return selected


def source_key(row):
    return normalized(row["src"])


def news_documents(rows, seed):
    counts = Counter((row["doc"], row["lp"]) for row in rows)
    documents = sorted({row["doc"] for row in rows})
    directions = sorted({row["lp"] for row in rows})
    matrix = np.array([[counts[doc, lp] for lp in directions] for doc in documents])
    matrix = np.column_stack((matrix, matrix.sum(axis=1)))
    matrix = matrix / matrix.sum(axis=0)
    rng = np.random.default_rng(seed)
    candidates = rng.random((8192, len(documents))) < 0.10

    def loss(shares):
        # Keep coverage ahead of fractional balance for sparse directions.
        return np.square(shares[..., :-1] - 0.10).mean(axis=-1) + (
            6 * np.square(shares[..., -1] - 0.10) + 10 * (shares[..., :-1] < 1e-10).sum(axis=-1)
        )

    selected = candidates[np.argmin(loss(candidates @ matrix))].copy()
    for _ in range(len(documents)):
        current = selected @ matrix
        alternatives = current + matrix * np.where(selected, -1, 1)[:, None]
        step = int(np.argmin(loss(alternatives)))
        if loss(alternatives[step]) >= loss(current) - 1e-12:
            break
        selected[step] = not selected[step]
    return {doc for doc, keep in zip(documents, selected) if keep}


def software_documents(rows):
    counts = Counter(row["doc"] for row in rows)
    coverage = {doc: len({row["lp"] for row in rows if row["doc"] == doc}) for doc in counts}
    eligible = [doc for doc, n in counts.items() if 0.08 <= n / len(rows) <= 0.12]
    if not eligible:
        raise ValueError("No complete software block between 8% and 12% of the software rows")
    return {min(eligible, key=lambda doc: (-coverage[doc], abs(counts[doc] / len(rows) - 0.10), doc))}


def prepare_holdouts(data, output, seed=42):
    rows = read(data / "test.jsonl")
    selected = {
        "news": news_documents([r for r in rows if r["domain"] == "news"], seed),
        "software": software_documents([r for r in rows if r["domain"] == "software"]),
    }
    test = {
        domain: [r for r in rows if r["domain"] == domain and r["doc"] in docs] for domain, docs in selected.items()
    }
    keys = {source_key(r) for items in test.values() for r in items}
    held_docs = set.union(*selected.values())
    replay = read(data / "absolute/train.jsonl")
    validation = read(data / "absolute/dev-scaled.jsonl")
    previous = len(replay), len(validation)
    replay = [r for r in replay if source_key(r) not in keys]
    validation = [r for r in validation if source_key(r) not in keys]
    additions = [r for r in rows if r["doc"] not in held_docs]
    before_purge = len(additions)
    additions = [r for r in additions if source_key(r) not in keys]
    for row in additions:
        row["target"] = row["gold"] / 100
    train = replay + additions
    assert not {source_key(r) for r in train} & keys
    assert not {r["doc"] for r in additions} & held_docs
    random.Random(seed).shuffle(train)
    out = output / "data"
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "dev.jsonl", validation)
    write_rows(out / "wmt26-train.jsonl", additions)
    stats = {}
    for domain, holdout in test.items():
        write_rows(out / f"wmt26-{domain}-test.jsonl", holdout)
        stats[domain] = dict(
            rows=len(holdout),
            documents=sorted(selected[domain]),
            directions=dict(sorted(Counter(r["lp"] for r in holdout).items())),
            total_domain_rows=sum(r["domain"] == domain for r in rows),
        )
    manifest = dict(
        seed=seed,
        held_out=stats,
        train_rows=len(train),
        replay_rows=len(replay),
        wmt26_training_rows=len(additions),
        wmt26_purged_source_overlap=before_purge - len(additions),
        wmt26_training_by_domain=dict(sorted(Counter(r["domain"] for r in additions).items())),
        dev_rows=len(validation),
        replay_removed=previous[0] - len(replay),
        dev_removed=previous[1] - len(validation),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def attach_references(data, archive, annotations, output, grouped=False):
    domain_run = data / "eole/wmt26-domain-holdouts"
    rng = random.Random(42)
    prior = read(data / "absolute/train.jsonl")
    current = read(domain_run / "data/wmt26-train.jsonl")
    dev = read(domain_run / "data/dev.jsonl")
    tests = {name: read(domain_run / "data" / f"wmt26-{name}-test.jsonl") for name in ("news", "software")}
    if grouped:
        excluded = {normalized(row["src"]) for rows in (dev, *tests.values()) for row in rows}
        prior = [row for row in prior if normalized(row["src"]) not in excluded]
        current = [row for row in current if normalized(row["src"]) not in excluded]
        previous = {
            (row["year"], row["lp"], row["protocol"], row["doc"], row["segment"], row["src"], row["system"], row["mt"])
            for row in read(domain_run / "xcomet-xl/data/train.jsonl")
        }
        train = grouped_sample(prior, 14400, rng, previous) + grouped_sample(current, 9600, rng, previous)
    else:
        train = rng.sample(prior, 6000) + rng.sample(current, 4000)
    rng.shuffle(train)
    by_direction = defaultdict(list)
    for row in dev:
        by_direction[row["lp"]].append(row)
    dev = [row for rows in by_direction.values() for row in rng.sample(rows, min(len(rows), 128))]
    datasets = {"train": train, "dev": dev, **tests}

    @lru_cache(maxsize=None)
    def archived(year, direction):
        roots = archive / year
        path = roots / "references" / f"{direction}.refA.txt"
        if not path.is_file():
            return None
        (source,) = (roots / "sources").glob(f"{direction}.*")
        # These are positional standard references in the same archive used to build the gold rows.
        if source.suffix != ".txt":
            return None
        sources = source.read_text(encoding="utf-8").splitlines()
        targets = path.read_text(encoding="utf-8").splitlines()
        if len(sources) != len(targets):
            return None
        return sources, targets

    needed = {
        (row["lp"], row["doc"], row["segment"], row["src"])
        for rows in datasets.values()
        for row in rows
        if row["year"] == "wmt26"
    }
    refs = defaultdict(lambda: defaultdict(set))
    for raw_direction, records in json.loads(annotations.read_text()).items():
        if not isinstance(records, list):
            continue
        direction = raw_direction.split()[0]
        for record in records:
            for item in record.get("item", []):
                if not isinstance(item, dict):
                    continue
                try:
                    doc, segment = item["item_id"].rsplit("_###_", 1)
                    key = (direction, doc, int(segment), item["src"])
                except (KeyError, ValueError):
                    continue
                if key not in needed:
                    continue
                for name in ("Human (from scratch)", "Human (postediting)"):
                    value = item.get("tgt", {}).get(name)
                    if isinstance(value, str) and value.strip() and value != "[No translation supplied]":
                        refs[key][name].add(value)
    output = output
    output.mkdir(parents=True, exist_ok=False)
    summary = {}
    for name, rows in datasets.items():
        coverage = Counter()
        for row in rows:
            if row["year"] == "wmt26":
                key = (row["lp"], row["doc"], row["segment"], row["src"])
                for kind in ("Human (from scratch)", "Human (postediting)"):
                    options = refs[key][kind]
                    if len(options) == 1:
                        row["ref"] = next(iter(options))
                        row["ref_kind"] = kind
                        break
            else:
                aligned = archived(row["year"], row["lp"])
                if aligned is not None:
                    source, reference = aligned
                    i = row["segment"]
                    if (
                        i < len(source)
                        and source[i] == row["src"]
                        and reference[i].strip()
                        and reference[i] != "[No translation supplied]"
                    ):
                        row["ref"] = reference[i]
                        row["ref_kind"] = "Official refA"
        if name == "train" and not grouped:
            paired = [r for r in rows if "ref" in r]
            allowed = {id(r) for r in rng.sample(paired, min(len(paired), 3000))}
            for row in paired:
                if id(row) not in allowed:
                    del row["ref"], row["ref_kind"]
        for row in rows:
            if "ref_kind" in row:
                coverage[row["ref_kind"]] += 1
        with (output / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=stream)
        summary[name] = dict(
            rows=len(rows),
            reference_rows=sum(coverage.values()),
            reference_types=dict(coverage),
            reference_directions=sorted({r["lp"] for r in rows if "ref" in r}),
        )
    (output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def text_offsets(text):
    """Map UTF-16 boundaries used by Pearmut to Python character offsets."""
    boundaries = {0: 0}
    offset = 0
    for i, char in enumerate(text, 1):
        offset += 1 + (ord(char) > 0xFFFF)
        boundaries[offset] = i
    return boundaries


def gold_spans(target, raw):
    if not isinstance(raw, list):
        return None
    offsets = text_offsets(target) if raw else {}
    output = []
    for span in raw:
        if not isinstance(span, dict) or span.get("severity") not in {"minor", "major"}:
            return None
        start, end = span.get("start_i"), span.get("end_i")
        if type(start) is not int or type(end) is not int or start > end:
            return None
        if start not in offsets or end + 1 not in offsets:
            return None  # Includes UI special tokens and invalid Unicode boundaries.
        output.append(dict(start=offsets[start], end=offsets[end + 1], severity=span["severity"]))
    return output


def prepare_raters(repo, annotations, domain_run, output):
    script = repo / "humeval/07-build_synthetic_references.py"
    spec = importlib.util.spec_from_file_location("wmt26_span_filters", script)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    data = domain_run / "data"
    splits = {"train": "wmt26-train", "news": "wmt26-news-test", "software": "wmt26-software-test"}
    blocked = {normalized(row["src"]) for row in read(data / "dev.jsonl")}
    labels = {}
    for split, name in splits.items():
        for row in read(data / f"{name}.jsonl"):
            if split == "train" and normalized(row["src"]) in blocked:
                continue
            key = row["lp"], row["doc"], row["segment"], row["system"]
            if key in labels:
                raise ValueError(f"Duplicate scalar row {key}")
            labels[key] = split, row
    with annotations.open(encoding="utf-8") as stream:
        raw = {key: lines for key, lines in json.load(stream).items() if isinstance(lines, list)}
    content = official.apply_resets_and_remove_noncontent(raw)
    displayed, _ = official.remove_non_displayed_annotations(content)
    filtered, _, _ = official.remove_low_reliability_users(displayed)
    del raw, content, displayed
    references = defaultdict(lambda: defaultdict(set))
    kinds = ("Human (from scratch)", "Human (postediting)")
    for direction, lines in filtered.items():
        lp = official.normalise_direction(direction)
        for line in lines:
            for item in line["item"]:
                key = lp, item["item_id"], item["src"]
                for kind in kinds:
                    ref = item["tgt"].get(kind)
                    if isinstance(ref, str) and ref.strip() and ref != "[No translation supplied]":
                        references[key][kind].add(ref)
    seen = Counter()
    score_sum = Counter()
    summary = {split: Counter() for split in splits}
    output.mkdir(exist_ok=True)
    with ExitStack() as stack:
        outputs = {
            split: stack.enter_context((output / f"{split}.jsonl").open("w", encoding="utf-8")) for split in splits
        }
        for direction, lines in filtered.items():
            lp = official.normalise_direction(direction)
            for line in lines:
                for item, annotations in zip(line["item"], line["annotation"], strict=True):
                    domain, doc, segment = official.split_item_id(item["item_id"])
                    for system, annotation in annotations.items():
                        key = lp, f"{domain}_###_{doc}", segment, system
                        if key not in labels or not isinstance(annotation, dict):
                            continue
                        score = official._finite_score(annotation.get("score"))
                        if score is None:
                            continue
                        split, row = labels[key]
                        target = item["tgt"][system]
                        if target != row["mt"] or item["src"] != row["src"]:
                            raise ValueError(f"Displayed text does not match the retained scalar row {key}")
                        seen[key] += 1
                        score_sum[key] += score
                        spans = gold_spans(target, annotation.get("error_spans"))
                        result = dict(row, rater=line["user_id"], target=score / 100, spans=spans)
                        options = references.get((lp, item["item_id"], item["src"]), {})
                        for kind in kinds:
                            values = options.get(kind, ())
                            if len(values) == 1:
                                result.update(ref=next(iter(values)), ref_kind=kind)
                                summary[split]["with_reference"] += 1
                                break
                        summary[split]["rater_rows"] += 1
                        if spans is not None:
                            summary[split]["complete_span_rater_rows"] += 1
                            summary[split]["positive_span_rater_rows"] += bool(spans)
                            summary[split].update(span["severity"] for span in spans)
                        print(json.dumps(result, ensure_ascii=False), file=outputs[split])
    for key, (_, row) in labels.items():
        if seen[key] != row["n_annotations"] or not isclose(score_sum[key] / seen[key], row["gold"]):
            raise ValueError(f"Span artifact disagrees with official scalar row {key}")
    for split in splits:
        summary[split]["unique_outputs"] = sum(name == split for name, _ in labels.values())
    (output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def key(row):
    return row["lp"], row["doc"], row["segment"], row["system"]


def rater_statistics(rows):
    pools = defaultdict(list)
    for row in rows:
        pools[row["lp"], row["rater"]].append(row["target"] * 100)
    stats = {
        rater: (float(np.mean(values)), float(np.std(values)))
        for rater, values in pools.items()
        if len(values) >= 20 and np.ptp(values) > 0
    }
    return stats, len(pools)


def collapse(rows, stats):
    raw = defaultdict(list)
    covered = defaultdict(list)
    for row in rows:
        k = key(row)
        value = row["target"] * 100
        raw[k].append(value)
        parameters = stats.get((row["lp"], row["rater"]))
        if parameters is not None:
            mu, sigma = parameters
            covered[k].append((value - mu) / sigma)
    # Keep only outputs for which every rating has an eligible rater transform.
    z = {k: float(np.mean(values)) for k, values in covered.items() if len(values) == len(raw[k])}
    return raw, z


def write_normalized(path, rows, aggregate_z, low, high):
    if not low < high:
        raise ValueError("The cESA scale anchors must be finite and increasing")
    path.mkdir(exist_ok=True)
    seen = set()
    with (path / "train-outputs.jsonl").open("w", encoding="utf-8") as outputs:
        for row in rows:
            k = key(row)
            if k not in aggregate_z or k in seen:
                continue
            seen.add(k)
            aggregated = {name: value for name, value in row.items() if name not in ("rater", "spans", "target")}
            z = aggregate_z[k]
            target = max(0.0, min(1.0, (z - low) / (high - low)))
            print(
                json.dumps(
                    {**aggregated, "target_raw": row["gold"] / 100, "cesa_z": z, "target": target}, ensure_ascii=False
                ),
                file=outputs,
            )
    metadata = dict(
        rows=len(seen),
        clipped_low=sum(z < low for z in aggregate_z.values()),
        clipped_high=sum(z > high for z in aggregate_z.values()),
        low_anchor=low,
        high_anchor=high,
    )
    (path / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def normalize_training(rows, output):
    stats, _ = rater_statistics(rows)
    raw, train_z = collapse(rows, stats)
    zero = [z for key, z in train_z.items() if len(raw[key]) > 1 and all(r == 0 for r in raw[key])]
    perfect = [z for key, z in train_z.items() if len(raw[key]) > 1 and all(r == 100 for r in raw[key])]
    if not zero or not perfect:
        raise ValueError("Both unanimous endpoint groups are required")
    return write_normalized(output, rows, train_z, float(np.mean(zero)), float(np.mean(perfect)))


def band(row):
    y = row["gold"]
    if y <= 25:
        return "low"
    if 50 <= y <= 75:
        return "middle"
    if y >= 90:
        return "high"


def prepare_anchors(run, path):
    forbidden = {
        normalized(r["src"]) for name in ("dev", "news", "software") for r in read(run / "data" / f"{name}.jsonl")
    }
    groups = defaultdict(lambda: defaultdict(dict))
    for row in read(run / "cesa/train.jsonl"):
        label = band(row)
        if row["domain"] not in ("news", "software") or "ref" not in row or not label:
            continue
        key = normalized(row["src"])
        if key not in forbidden:
            groups[row["domain"], row["doc"], row["lp"], key][label][row["system"]] = row
    rng = random.Random(113)
    selected, used = [], set()
    for domain in ("news", "software"):
        buckets = defaultdict(list)
        for key, bands in groups.items():
            if key[0] == domain and len(bands) == 3:
                buckets[key[1]].append(key)
        for keys in buckets.values():
            rng.shuffle(keys)
        docs = sorted(buckets)
        picked = 0
        while picked < 18 and docs:
            for doc in list(docs):
                key = buckets[doc].pop()
                if not buckets[doc]:
                    docs.remove(doc)
                if key[-1] in used:
                    continue
                used.add(key[-1])
                for label, rows in groups[key].items():
                    selected.append({**rng.choice(list(rows.values())), "anchor_band": label})
                picked += 1
                if picked == 18:
                    break
        if picked != 18:
            raise ValueError(f"{domain} supplied only {picked} independent anchor source texts")
    with path.open("w", encoding="utf-8") as stream:
        for row in selected:
            print(json.dumps(row, ensure_ascii=False), file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Extracted mt-metrics-eval-v2 archive")
    parser.add_argument("--wmt26-repo", required=True, type=Path, help="Official General MT repository checkout")
    parser.add_argument("--annotations", required=True, type=Path, help="Official WMT26 annotation export")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="comet26-", dir=output.parent) as temp:
        scratch = Path(temp)
        raw = scratch / "wmt26.jsonl"
        corpus = scratch / "corpus"
        domain = corpus / "eole/wmt26-domain-holdouts"
        intermediate = domain / "xcomet-xl/data"
        prepared = scratch / "prepared"
        prepared.mkdir()
        import_wmt26(args.wmt26_repo, args.annotations, raw)
        prepare_archive(args.archive, corpus, raw)
        sample_dev(corpus / "dev.jsonl", corpus / "dev-scaled.jsonl")
        prepare_replay(corpus, corpus / "absolute")
        prepare_holdouts(corpus, domain)
        attach_references(corpus, args.archive, args.annotations, intermediate)
        grouped = scratch / "grouped"
        attach_references(corpus, args.archive, args.annotations, grouped, grouped=True)
        (prepared / "grouped-data").mkdir()
        shutil.copy2(grouped / "train.jsonl", prepared / "grouped-data/train.jsonl")
        (prepared / "data").mkdir()
        for split in ("dev", "news", "software"):
            shutil.copy2(intermediate / f"{split}.jsonl", prepared / "data" / f"{split}.jsonl")
        shutil.copy2(domain / "data/manifest.json", prepared / "holdout-manifest.json")
        prepare_raters(args.wmt26_repo, args.annotations, domain, prepared / "cesa")
        # Retain train rater evidence and normalized aggregate outputs used by trainers.
        normalize_training(read(prepared / "cesa/train.jsonl"), prepared / "cesa/z-normalized")
        prepare_anchors(prepared, prepared / "anchor-rows.jsonl")
        prepared.rename(output)


if __name__ == "__main__":
    main()
