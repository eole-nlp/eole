"""Score paired COMET heads or MetricX and report segment and selection metrics."""

import argparse
import itertools
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata


def segment_metrics(rows, keys, draws, rng):
    """Resample whole sources. Each pair contributes once per copy of its source."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["doc"], row["seg"]].append(i)
    v = np.array([[r[k] for k in ["gold", *keys]] for r in rows], dtype=float)
    if not np.isfinite(v).all():
        raise ValueError("Non-finite score or human rating")
    pairs = [
        (i, j)
        for group in groups.values()
        for i, j in itertools.combinations(group, 2)
        if v[i, 0] != v[j, 0] and rows[i]["mt"] != rows[j]["mt"]
    ]
    sums = np.zeros_like(v)
    if pairs:
        i, j = np.array(pairs).T
        signs = np.sign(v[i] - v[j])
        wins = (1 + signs[:, 0, None] * signs[:, 1:]) / 2
        np.add.at(sums, i, np.column_stack([np.ones(len(i)), wins]))

    def metrics(idx):
        x = v[idx]
        a = sums[idx].sum(0)
        # Constant scores and draws without comparable pairs have undefined statistics.
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.stack(
                [
                    a[1:] / a[0],
                    np.corrcoef(rankdata(x, axis=0).T)[0, 1:],
                    np.corrcoef(x.T)[0, 1:],
                    [kendalltau(x[:, 0], y)[0] for y in x[:, 1:].T],
                ],
                axis=1,
            )

    point = metrics(np.arange(len(rows)))
    blocks = list(groups.values())
    boot = []
    for _ in range(draws):
        ids = rng.integers(len(blocks), size=len(blocks))
        m = metrics(np.concatenate([blocks[i] for i in ids]))
        boot.append(m[1] - m[0])
    return point, np.asarray(boot)


def winners(frame, keys, draws):
    """Each distinct source gets one vote, split uniformly over tied winners."""
    by = ["lp", "doc", "seg"]
    eligible = frame.groupby(by).mt.transform("nunique") > 1
    d = frame[eligible]
    if d.empty:
        raise ValueError("No sources with distinct translations")
    groups = d.groupby(by)
    table = groups.gold.agg(["max", "mean"])
    for k in keys:
        best = d[d[k] == groups[k].transform("max")]
        table[k] = best.groupby(by).gold.mean()
    if "old" in keys:
        table["delta"] = table.new - table.old
    result = table.groupby(level=0).mean()
    result.loc["macro"] = result.mean()
    result["sources"] = table.groupby(level=0).size()
    result.loc["macro", "sources"] = len(table)
    if draws:
        rng = np.random.default_rng(26)
        samples = []
        for lp, group in table.groupby(level=0):
            y = group.delta.to_numpy()
            samples.append(np.array([rng.choice(y, len(y)).mean() for _ in range(draws)]))
            result.loc[lp, ["low", "high"]] = np.quantile(samples[-1], [0.025, 0.975])
        result.loc["macro", ["low", "high"]] = np.quantile(np.mean(samples, axis=0), [0.025, 0.975])
    return result


def diagnostics(d, model, split):
    for lp, g in d.groupby("lp"):
        x = g[["gold", "old"]]
        src = g.groupby(["doc", "seg"])
        avg = src[["gold", "old"]].transform("mean")
        z = x - avg
        scale = x.gold.std() * x.old.std()
        yield dict(
            model=model,
            split=split,
            lp=lp,
            n=len(g),
            sources=len(src),
            systems=g.system.nunique(),
            perfect=(x.gold == (0 if split == "paper" else 100)).mean(),
            score_sd=x.old.std(),
            pearson=x.gold.corr(x.old),
            within_source=z.gold.corr(z.old),
            between_source=avg.gold.corr(avg.old),
            within_cov=z.gold.cov(z.old) / scale,
            between_cov=avg.gold.cov(avg.old) / scale,
        )


def summarize(path, draws):
    model, split, mode = path.stem.split(".")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or mode not in ("qe", "ref"):
        raise ValueError(f"Expected nonempty MODEL.SPLIT.qe.jsonl or MODEL.SPLIT.ref.jsonl: {path}")
    single = model == "metricx"
    keys = ["quality"] if single else ["old", "new"]
    frame = pd.DataFrame(rows)
    top = winners(frame, keys, 0 if single else 2 * draws)
    if not single and "span" in frame and (model.startswith("xcomet") or mode == "ref"):
        keys.append("span")
    groups = defaultdict(list)
    for row in rows:
        groups[row["lp"]].append(row)
    rng = np.random.default_rng(26)
    points = []
    boots = []
    records = []

    def emit(lp, n, p, b):
        values = dict(zip(keys, p))
        if not single:
            values["delta"] = p[1] - p[0]
            if draws:
                values["delta_low"], values["delta_high"] = np.nanquantile(b, [0.025, 0.975], axis=0)
        for version, (agreement, spearman, pearson, tau) in values.items():
            records.append(
                dict(
                    model=model,
                    set=split,
                    mode=mode,
                    lp=lp,
                    n=n,
                    version=version,
                    agreement=agreement,
                    spearman=spearman,
                    pearson=pearson,
                    kendall_b=tau,
                )
            )

    for lp, group in sorted(groups.items()):
        p, b = segment_metrics(group, keys, 0 if single else draws, rng)
        points.append(p)
        boots.append(b)
        emit(lp, len(group), p, b)
    emit("macro", len(rows), np.mean(points, 0), np.mean(boots, 0))
    stats = pd.DataFrame(records)
    if single:
        stats["winner"] = stats.lp.map(top.quality)
        stats = stats.rename(columns={"set": "split", "kendall_b": "tau"})
        return {
            f"metricx-{mode}": stats[["lp", "n", "agreement", "spearman", "pearson", "tau", "winner", "split", "mode"]]
        }
    report = {"results": stats, "winners": top.reset_index().assign(model=model, split=split, mode=mode)}
    if "span" in keys and mode == "ref":
        report["diagnostics"] = pd.DataFrame(diagnostics(frame, model, split))
    return report


def comparisons(stats, output, releases):
    """Compare to published Table 1 values and optional checkpoint evaluation.json files."""
    # Pearson and Kendall in Table 1 order (https://arxiv.org/pdf/2310.10482#page=7).
    targets = {
        ("xcomet26-xl", "old"): [(0.556, 0.399), (0.653, 0.414), (0.611, 0.448), (0.607, 0.420)],
        ("xcomet26-xxl", "old"): [(0.554, 0.390), (0.644, 0.435), (0.628, 0.470), (0.609, 0.432)],
        ("xcomet26-xl", "span"): [(0.447, 0.374), (0.561, 0.389), (0.534, 0.445), (0.514, 0.402)],
        ("xcomet26-xxl", "span"): [(0.446, 0.332), (0.597, 0.415), (0.533, 0.439), (0.525, 0.395)],
    }
    published, holdouts = [], []
    for row in stats.round(6).itertuples():
        key = (row.model, row.version)
        if row.set == "paper" and row.mode == "ref" and key in targets:
            r, t = targets[key][["zh-en", "en-de", "en-ru", "macro"].index(row.lp)]
            published.append(
                dict(
                    model=row.model,
                    score=row.version,
                    lp=row.lp,
                    n=row.n,
                    paper_r=r,
                    rerun_r=row.pearson,
                    difference_r=round(row.pearson - r, 6),
                    paper_tau=t,
                    rerun_tau=row.kendall_b,
                    difference_tau=round(row.kendall_b - t, 6),
                )
            )
        if releases and row.lp == "macro" and row.set != "paper" and row.version in ("old", "new"):
            path = releases / f"{row.model}-eole-fp16" / "evaluation.json"
            version = "original" if row.version == "old" else "tuned"
            release = json.loads(path.read_text())["holdout"][row.set][row.mode][version]
            holdouts.append(
                dict(
                    model=row.model,
                    set=row.set,
                    mode=row.mode,
                    version=row.version,
                    n=row.n,
                    release_agreement=round(release["preference"], 6),
                    agreement=row.agreement,
                    release_spearman=round(release["spearman"], 6),
                    spearman=row.spearman,
                    pearson=row.pearson,
                    tau=row.kendall_b,
                )
            )
    if published:
        pd.DataFrame(published).to_csv(output / "paper.csv", index=False)
    if holdouts:
        pd.DataFrame(holdouts).to_csv(output / "holdouts.csv", index=False)


def controls(root):
    """Check the MQM subset against archived reference-A metric predictions."""
    from scipy.stats import pearsonr

    subset = pd.DataFrame(paper(root))
    for metric, targets in [
        ("BLEURT-20", [(0.462, 0.336), (0.568, 0.380), (0.498, 0.379)]),
        ("COMET-22", [(0.423, 0.335), (0.581, 0.369), (0.516, 0.391)]),
    ]:
        for lp, (r, t) in zip(["zh-en", "en-de", "en-ru"], targets):
            scores = defaultdict(list)
            for line in (root / f"metric-scores/{lp}/{metric}-refA.seg.score").read_text().splitlines():
                system, value = line.split()
                scores[system].append(value)
            g = subset[subset.lp == lp]
            values = [float(scores[row.system][row.segment]) for row in g.itertuples()]
            yield dict(
                model=metric,
                lp=lp,
                n=len(g),
                pearson=pearsonr(g.gold, values)[0],
                tau=kendalltau(g.gold, values)[0],
                published_r=r,
                published_tau=t,
            )


def report(args):
    tables = defaultdict(list)
    seen = set()
    for path in sorted(args.inputs):
        if path.stem in seen:
            raise ValueError(f"Repeated run: {path.stem}")
        seen.add(path.stem)
        for name, table in summarize(path, args.draws).items():
            tables[name].append(table)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.wmt22:
        pd.DataFrame(controls(args.wmt22)).to_csv(args.output / "controls.csv", index=False)
    for name, parts in tables.items():
        table = pd.concat(parts, ignore_index=True)
        if name == "results":
            comparisons(table, args.output, args.releases)
        table.to_csv(
            args.output / f"{name}.csv", index=False, float_format="%.6f" if name == "results" else None, na_rep="nan"
        )


def paper(root):
    for lp in ["zh-en", "en-de", "en-ru"]:

        def lines(f):
            return (root / f).read_text().splitlines()

        src = lines(f"sources/{lp}.txt")
        docs = lines(f"documents/{lp}.docs")
        ref = lines(f"references/{lp}.refA.txt")
        gold = defaultdict(list)
        for line in lines(f"human-scores/{lp}.mqm.seg.score"):
            k, y = line.split()
            gold[k].append(y)
        n = 0
        for k, ys in gold.items():
            if k == "refA":
                continue
            mt = lines(f"system-outputs/{lp}/{k}.txt")
            if not len(mt) == len(ys) == len(src) == len(ref) == len(docs):
                raise ValueError(f"Unaligned WMT22 files for {lp} {k}")
            for i, y in enumerate(ys):
                if y != "None" and docs[i].startswith("news"):
                    yield dict(
                        lp=lp,
                        doc=docs[i],
                        segment=i,
                        system=k,
                        src=src[i],
                        mt=mt[i],
                        ref=ref[i],
                        gold=float(y),
                    )
                    n += 1
        if n != (7575 if lp == "zh-en" else 4500):
            raise ValueError(f"Unexpected WMT22 news count for {lp}: {n}")


def comet_predictor(args):
    import torch
    from safetensors import safe_open
    from eole.training.comet import capture, predict, scorer_components

    device = torch.device(args.device)
    model, tok, modes, weights, fn = scorer_components(args.adapted, device)
    original = deepcopy(model.estimator).eval()
    with safe_open(args.base / "model.00.safetensors", framework="pt") as f:
        original.load_state_dict(
            {k.removeprefix("estimator."): f.get_tensor(k) for k in f.keys() if k.startswith("estimator.")}
        )

    @torch.inference_mode()
    def score(rows, mode):
        cache = capture(model, tok, mode, rows, args.batch_size)
        values = {"old": predict(original, cache, weights, device, fn), "new": cache["original"]}
        if "ref" in modes:
            values["span"] = cache["penalty"]
        return values

    return modes, score


def metricx_predictor(args):
    from eole.scorers.eole_metricx import EoleMetricXQEScorer, EoleMetricXScorer

    config = SimpleNamespace(
        metricx_model=str(args.metricx.resolve()),
        metricx_device=args.device,
        metricx_compute_dtype="fp32",
        metricx_batch_size=args.batch_size,
    )

    def score(rows, mode):
        scorer = (EoleMetricXScorer if mode == "ref" else EoleMetricXQEScorer)(config)
        fields = ["mt", "src"] + (["ref"] if mode == "ref" else [])
        rows.sort(key=lambda r: sum(len(r[k]) for k in fields))
        refs = [r["ref"] for r in rows] if mode == "ref" else None
        errors = scorer.score_segments([r["mt"] for r in rows], refs, [r["src"] for r in rows])
        return {"quality": -np.asarray(errors)}

    return ("qe", "ref"), score


def score(args):
    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    if args.metricx:
        name = "metricx"
        modes, predictor = metricx_predictor(args)
    else:
        if (
            not args.base
            or not args.name
            or "." in args.name
            or Path(args.name).name != args.name
            or args.name == "metricx"
        ):
            raise ValueError("Provide --base and a COMET --name without dots or slashes")
        name = args.name
        modes, predictor = comet_predictor(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        if split == "paper":
            rows = list(paper(args.wmt22))
        else:
            rows = [json.loads(line) for line in (args.data / "data" / f"{split}.jsonl").read_text().splitlines()]
        for mode in modes:
            subset = [r for r in rows if mode == "qe" or "ref" in r]
            if not subset:
                raise ValueError(f"Empty {split} {mode} subset")
            path = args.output / f"{name}.{split}.{mode}.jsonl"
            print(f"Scoring {len(subset)} outputs for {path}", flush=True)
            values = predictor(subset, mode)
            if any(len(v) != len(subset) for v in values.values()):
                raise ValueError("Wrong number of predictions")
            tmp = path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as f:
                for i, r in enumerate(subset):
                    row = {k: r[k] for k in ["lp", "doc", "system", "mt", "gold"]}
                    row["seg"] = r["segment"]
                    row.update({k: float(v[i]) for k, v in values.items()})
                    print(json.dumps(row, allow_nan=False), file=f)
            tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("score", help="Save segment predictions from local Eole checkpoints")
    family = run.add_mutually_exclusive_group(required=True)
    family.add_argument("--adapted", type=Path)
    family.add_argument("--metricx", type=Path)
    run.add_argument("--base", type=Path, help="Original converted COMET directory")
    run.add_argument("--name", help="COMET checkpoint label, e.g. xcomet26-xl")
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--batch-size", type=int, default=16)
    run.add_argument("--data", type=Path, help="Prepared COMET26 directory")
    run.add_argument("--wmt22", type=Path, help="Extracted mt-metrics-eval-v2/wmt22 directory")
    run.add_argument("--splits", nargs="+", choices=["news", "software", "paper"], default=["news", "software"])
    run.add_argument("--output", type=Path, required=True)
    stats = commands.add_parser("report", help="Aggregate MODEL.SPLIT.MODE.jsonl files on CPU")
    stats.add_argument("--releases", type=Path, help="Directory of MODEL-eole-fp16/evaluation.json files")
    stats.add_argument("--wmt22", type=Path, help="Also evaluate archived BLEURT and COMET controls")
    stats.add_argument("inputs", nargs="+", type=Path)
    stats.add_argument(
        "--draws", type=int, default=1000, help="Bootstrap draws (twice as many for winners), 0 disables"
    )
    stats.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        if "paper" in args.splits and not args.wmt22:
            parser.error("paper needs --wmt22")
        if set(args.splits) - {"paper"} and not args.data:
            parser.error("news and software need --data")
        score(args)
    else:
        if args.draws < 0:
            parser.error("--draws must be nonnegative")
        report(args)


if __name__ == "__main__":
    main()
