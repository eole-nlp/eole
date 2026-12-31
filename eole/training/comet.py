"""Fit a native COMET sentence-score head using human rankings and scalar targets."""

from collections import defaultdict
from copy import deepcopy
from itertools import combinations
import hashlib
import json
from pathlib import Path
import random
import shutil
import unicodedata

import numpy as np
from safetensors.torch import load_file, save_file
from scipy.stats import rankdata
import torch
from torch.nn import functional as F

from eole.config.run import TrainConfig
from eole.training.statistics import Statistics
from eole.models.model import EncoderScoringModel
from eole.scorers.comet_inputs import build_comet_sentencepiece_transform, build_comet_training_rows
from eole.utils.logging import logger


def read(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def key(row):
    return row["lp"], row["doc"], row["segment"], row["system"]


def combined(head, features, penalty, weights):
    raw = head(features).squeeze(-1).clamp(max=1)
    if features.shape[1] == 1:
        regression = raw[:, 0] * sum(weights[:3])
    else:
        regression = torch.stack([raw[:, i] * weight for i, weight in enumerate(weights[:3])]).sum(dim=0)
    return regression + penalty * weights[3]


def predict(head, cache, weights, device, score_fn=combined):
    output = []
    with torch.inference_mode():
        for start in range(0, len(cache["features"]), 256):
            sample = slice(start, start + 256)
            output.append(
                score_fn(head, cache["features"][sample].to(device), cache["penalty"][sample].to(device), weights).cpu()
            )
    return torch.cat(output)


def stratum(row):
    return row["year"], row["lp"], row["protocol"]


def source(row):
    return row["doc"], row["segment"], row["src"]


def same_source_pairs(rows, min_gap=0, shared_reference=False):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        ref = row["ref"] if shared_reference else None
        groups[stratum(row), source(row), ref].append(i)
    for (cohort, _, _), indices in groups.items():
        for i, j in combinations(indices, 2):
            a, b = rows[i], rows[j]
            gap = a["gold"] - b["gold"]
            if gap and abs(gap) >= min_gap and a["mt"] != b["mt"]:
                yield cohort, (i, j) if gap > 0 else (j, i)


class Evaluation:
    def __init__(self, rows, mae_protocol=None):
        self.absolute = np.array([mae_protocol is None or r["protocol"] == mae_protocol for r in rows])
        if not self.absolute.any():
            raise ValueError(f"No rows for absolute-score protocol {mae_protocol}")
        self.gold = np.array([row["gold"] / 100 for row in rows])
        groups = defaultdict(list)
        pairs = defaultdict(list)
        for i, row in enumerate(rows):
            groups[stratum(row)].append(i)
        for cohort, pair in same_source_pairs(rows):
            pairs[cohort].append(pair)
        # Match compare.py: report ranks for strata with human comparisons.
        self.groups = [(np.array(groups[key]), np.array(value)) for key, value in pairs.items()]
        self.pair_count = sum(len(pairs) for _, pairs in self.groups)
        if not self.pair_count:
            raise ValueError("COMET evaluation requires at least one non-tied human comparison")

    def measures(self, values):
        preference, correct, spearman = [], [], []
        for indices, pairs in self.groups:
            left, right = pairs.T
            wins = np.where(values[left] == values[right], 0.5, values[left] > values[right])
            preference.append(wins.mean())
            correct.append(wins.sum())
            gold_ranks = rankdata(self.gold[indices])
            model_ranks = rankdata(values[indices])
            if np.ptp(gold_ranks) and np.ptp(model_ranks):
                spearman.append(np.corrcoef(gold_ranks, model_ranks)[0, 1])
        return dict(
            mae=float(np.abs(values[self.absolute] - self.gold[self.absolute]).mean()),
            preference=float(np.mean(preference)),
            pair_weighted=float(sum(correct) / self.pair_count),
            spearman=float(np.mean(spearman)),
            strata=len(self.groups),
            pairs=self.pair_count,
        )


def pair_pools(rows, paired):
    rng = random.Random(42)
    groups = defaultdict(list)
    strata = defaultdict(list)
    for i, row in enumerate(rows):
        ref = row["ref"] if paired else None
        groups[stratum(row), source(row), ref].append(i)
        strata[stratum(row), row["domain"]].append(i)
    same = defaultdict(list)
    cross = defaultdict(list)

    def preferences(i, j, minimum):
        left, right = rows[i], rows[j]
        gap = left["gold"] - right["gold"]
        if abs(gap) >= minimum and left["mt"] != right["mt"]:
            return (i, j) if gap > 0 else (j, i)

    for (cohort, _, _), indices in groups.items():
        pairs = [pair for pos, i in enumerate(indices) for j in indices[pos + 1 :] if (pair := preferences(i, j, 10))]
        same[cohort].extend(rng.sample(pairs, min(len(pairs), 8)))
    for (cohort, _), indices in strata.items():
        for i in indices:
            for j in rng.sample(indices, min(len(indices), 6)):
                if rows[i]["src"] != rows[j]["src"] and (pair := preferences(i, j, 20)):
                    cross[cohort].append(pair)
    return [[torch.tensor(sorted(set(pairs))) for pairs in by_cohort.values() if pairs] for by_cohort in (same, cross)]


def choose_pairs(pool, count, generator):
    cohorts = torch.randint(len(pool), (count,), generator=generator).tolist()
    return torch.stack([pool[i][torch.randint(len(pool[i]), (), generator=generator).item()] for i in cohorts])


def training_batches(training, count, seed):
    generator = torch.Generator().manual_seed(seed)
    while True:
        batch = {}
        for mode, (cache, same, cross) in training.items():
            same_ids, cross_ids = [choose_pairs(pool, count, generator).flatten() for pool in (same, cross)]
            batch[mode] = cache, torch.cat((same_ids, cross_ids))
        yield batch, 0


def sample_mode(cache, pairs, device):
    # Draw scalar rows on the training device, interleaved with each mode's head forward.
    scalar_ids = torch.randint(len(cache["features"]), (len(pairs) // 2,), device=device).cpu()
    indices = torch.cat((pairs, scalar_ids))
    return (
        cache["features"][indices].to(device),
        cache["penalty"][indices].to(device),
        cache["target"][scalar_ids].to(device),
    )


def ranking_loss(values):
    preferred, other = values.reshape(-1, 2).unbind(1)
    return F.softplus((other - preferred) / 0.12).mean()


class CometObjective:
    def __init__(self, original, weights, score_fn, device):
        self.inference = original
        self.weights = weights
        self.score_fn = score_fn
        self.device = device
        self.best = None

    @staticmethod
    def batch_size(batch):
        # Each batch has the same number of sampled pairs and scalar examples per mode.
        return 1

    def loss(self, head, batch):
        losses = []
        for cache, pairs in batch.values():
            features, penalty, target = sample_mode(cache, pairs, self.device)
            scores = self.score_fn(head, features, penalty, self.weights)
            same, cross, _ = scores.chunk(3)
            raw = head(features[-len(target) :]).squeeze(-1)
            loss = 0.65 * ranking_loss(same) + 0.35 * ranking_loss(cross)
            loss += 0.5 * F.mse_loss(raw, target[:, None].expand_as(raw))
            losses.append(loss)
        loss = torch.stack(losses).mean()
        return loss, Statistics(loss=loss.detach().item(), n_batchs=1)

    def validate(self, head, development, step):
        self.inference.load_state_dict(head.state_dict())
        metrics, gains = {}, []
        for mode, (cache, evaluation, baseline) in development.items():
            scores = predict(self.inference, cache, self.weights, self.device, self.score_fn)
            validation = evaluation.measures(scores.numpy())
            for metric in ("preference", "spearman"):
                gains.append(validation[metric] - baseline[metric])
                metrics[f"{mode}/{metric}"] = validation[metric]
        criterion = min(gains), float(np.mean(gains))
        logger.info("COMET step %d: minimum ranking gain %.5f, mean gain %.5f", step, *criterion)
        if self.best is None or criterion > self.best[0]:
            state = {key: value.detach().cpu().clone() for key, value in self.inference.state_dict().items()}
            self.best = criterion, step, state
        return Statistics(computed_metrics=metrics)


def kiwi_score(head, features, _penalty, _weights):
    return head(features[:, 0]).squeeze(-1).float()


def human_anchors(run):
    unique = {}
    for domain in ("news", "software"):
        unique[domain] = {}
        for row in read(run / "data" / f"{domain}.jsonl"):
            if row.get("ref_kind") == "Human (from scratch)":
                unique[domain].setdefault(row["lp"], {})[row["src"]] = dict(src=row["src"], mt=row["ref"])
    shared = unique["news"].keys() & unique["software"].keys()
    rows = {
        domain: [
            example
            for lp in sorted(shared)
            for example in list(unique[domain][lp].values())[: min(12, *(len(unique[d][lp]) for d in unique))]
        ]
        for domain in unique
    }
    return rows, sorted(shared)


def input_batches(mode, rows, model, tokenizer, batch_size):
    prepared = build_comet_training_rows(rows, tokenizer, model, with_reference=mode == "ref")
    order = sorted(
        range(len(prepared)),
        key=lambda i: min(
            model.max_positions,
            sum(len(prepared[i][key]) for key in ("src_ids", "mt_ids", "ref_ids") if key in prepared[i]),
        ),
    )
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        yield indices, [prepared[i] for i in indices]


def capture(model, tokenizer, mode, rows, batch_size):
    values, penalty = torch.empty(len(rows)), torch.zeros(len(rows))
    features = None
    for i, (indices, inputs) in enumerate(input_batches(mode, rows, model, tokenizer, batch_size)):
        batch_features, batch_penalty, batch_scores = model.comet_head_inputs(inputs)
        values[indices] = batch_scores.cpu().float()
        penalty[indices] = torch.tensor(batch_penalty)
        if batch_features.shape[1] != (3 if mode == "ref" else 1):
            raise ValueError(f"{mode}: unexpected number of native score views")
        if features is None:
            features = torch.empty((len(rows), *batch_features.shape[1:]), dtype=batch_features.dtype)
        features[indices] = batch_features.cpu()
        if i % 128 == 0:
            logger.info("%s frozen features: %d / %d", mode, i * batch_size + len(indices), len(rows))
    if features is None or not torch.isfinite(values).all():
        raise ValueError(f"{mode}: no native scores or non-finite scores")
    return dict(features=features, original=values, penalty=penalty)


def cache_split(out, name, model, tokenizer, rows, modes, batch_size, base):
    result = {}
    weights = base / "model.00.safetensors"
    assets = [weights, base / "config.json", base / "vocab.json"]
    assets.extend(base.glob("sentencepiece*.model"))
    if (base / "tokenizer.json").exists():
        assets.append(base / "tokenizer.json")
    identity = [
        (asset.name, asset.stat().st_size, asset.stat().st_mtime_ns) for asset in sorted(assets) if asset.exists()
    ]
    device = next(model.parameters()).device
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    for mode in modes:
        subset = [r for r in rows if mode == "qe" or "ref" in r]
        digest = hashlib.sha256(json.dumps(subset, sort_keys=True).encode()).hexdigest()
        stamp = [
            2,
            digest,
            str(weights.resolve()),
            identity,
            batch_size,
            hardware,
            str(torch.__version__),
        ]
        path = out / f"{name}.{mode}.pt"
        if path.exists():
            cached = torch.load(path, weights_only=True)
            if cached.get("stamp") != stamp:
                raise ValueError(
                    f"Stale COMET cache at {path}. Choose a new training.model_path or remove the stale feature cache."
                )
        else:
            cached = capture(model, tokenizer, mode, subset, batch_size)
            cached["stamp"] = stamp
            temporary = path.with_suffix(".tmp")
            torch.save(cached, temporary)
            temporary.replace(path)
        result[mode] = cached, subset
    return result


def normalized_training(root, cached_modes):
    label_dir = root / "cesa/z-normalized"
    metadata = json.loads((label_dir / "manifest.json").read_text())
    low, high = metadata["low_anchor"], metadata["high_anchor"]
    labels = {key(r): r for r in read(label_dir / "train-outputs.jsonl")}
    excluded = {normalized(r["src"]) for r in read(root / "anchor-rows.jsonl")}
    result = {}
    for mode, (cache, rows) in cached_modes.items():
        subset, keep = [], []
        for i, row in enumerate(rows):
            if normalized(row["src"]) in excluded:
                continue
            if row["protocol"] == "cesa":
                z = labels.get(key(row))
                if z is None:
                    continue
                if row["src"] != z["src"] or row["mt"] != z["mt"]:
                    raise ValueError(f"cESA text mismatch for {key(row)}")
                row = dict(row, gold=100 * (z["cesa_z"] - low) / (high - low), target=z["target"])
            subset.append(row)
            keep.append(i)
        same, cross = pair_pools(subset, mode == "ref")
        if not same or not cross:
            raise ValueError(f"{mode}: missing pairwise ranking supervision")
        train_cache = {k: cache[k][keep] for k in ("features", "penalty")}
        train_cache["target"] = torch.tensor([row.get("target", row["gold"] / 100) for row in subset])
        result[mode] = train_cache, same, cross
        logger.info(
            "%s: %d training rows, %d same-source pairs, %d cross-source pairs",
            mode,
            len(subset),
            sum(map(len, same)),
            sum(map(len, cross)),
        )
    return result


def scorer_components(base, device):
    model = EncoderScoringModel.from_model_dir(str(base), device, "fp16")
    if model.class_identifier == "xcomet_metric":
        modes, weights, score_fn = ("qe", "ref"), model.score_weights, combined
    elif model.class_identifier == "unified_metric" and model.input_segments == ["mt", "src"]:
        modes, weights, score_fn = ("qe",), None, kiwi_score
    else:
        raise ValueError("COMET training requires a native XCOMET or source+hypothesis Kiwi checkpoint")
    tokenizer = build_comet_sentencepiece_transform(model, str(base))
    return model, tokenizer, modes, weights, score_fn


def save_model(base, out, estimator):
    out.mkdir(exist_ok=True)
    name = "model.00.safetensors"
    state = load_file(str(base / name))
    for key, value in estimator.items():
        key = f"estimator.{key}"
        state[key] = value
    for key, value in state.items():
        if value.is_floating_point():
            state[key] = value.to(torch.float16)
    temporary = out / "model.safetensors.tmp"
    save_file(state, str(temporary), metadata={"format": "pt"})
    temporary.replace(out / name)
    config = json.loads((base / "config.json").read_text())
    config.setdefault("training", {})["compute_dtype"] = "fp16"
    temporary_config = out / "config.json.tmp"
    temporary_config.write_text(json.dumps(config, indent=2) + "\n")
    temporary_config.replace(out / "config.json")
    for asset in base.iterdir():
        if asset.is_file() and asset.name not in {name, "config.json"}:
            path = out / asset.name
            if not path.exists():
                try:
                    path.hardlink_to(asset)
                except OSError:
                    shutil.copyfile(asset, path)


def verify(selected, inputs, expected, batch_size, device):
    model, tokenizer, modes, _, _ = scorer_components(selected, device)
    errors = []
    for mode in modes:
        rows, values = inputs[mode], expected[mode]
        batches_in_order = list(input_batches(mode, rows, model, tokenizer, batch_size))
        for pos in sorted({len(batches_in_order) // 4, len(batches_in_order) // 2, 3 * len(batches_in_order) // 4}):
            indices, batch = batches_in_order[pos]
            actual = model.predict_scores(batch).float().numpy()
            errors.extend(np.abs(actual - values[indices]).tolist())
    if not errors:
        raise ValueError("No inputs available to verify the exported scorer")
    maximum = max(errors)
    if maximum > 0.002:
        raise ValueError(f"Exported native COMET scores differed from cached scores by {maximum:.6f}")
    return dict(rows=len(errors), max_error=maximum)


def prepare_comet_training(config: TrainConfig, device):
    running = config.training
    root, base, out = map(Path, (running.comet_data, running.train_from, running.model_path))
    if (out / "selected").resolve() == base.resolve():
        raise ValueError("COMET output would overwrite the starting checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    features = out / "features"
    features.mkdir(exist_ok=True)
    model, tokenizer, modes, weights, score_fn = scorer_components(base, device)
    original = deepcopy(model.estimator).eval()
    config.model = model.model_config
    vocabs = model.vocabs

    train_features = cache_split(
        features,
        "train",
        model,
        tokenizer,
        read(root / "grouped-data/train.jsonl"),
        modes,
        running.valid_batch_size,
        base,
    )
    splits = {
        name: cache_split(
            features,
            name,
            model,
            tokenizer,
            read(root / "data" / f"{name}.jsonl"),
            modes,
            running.valid_batch_size,
            base,
        )
        for name in ("dev", "news", "software")
    }
    human, _ = human_anchors(root)
    anchors = {
        name: cache_split(features, f"{name}-human", model, tokenizer, rows, ("qe",), running.valid_batch_size, base)[
            "qe"
        ][0]
        for name, rows in human.items()
    }
    del model, tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    train = normalized_training(root, train_features)
    development = {}
    for mode, (cache, rows) in splits.pop("dev").items():
        evaluation = Evaluation(rows, mae_protocol="esa-merged")
        scores = predict(original, cache, weights, device, score_fn).float()
        torch.testing.assert_close(scores, cache["original"], atol=0.002, rtol=0)
        development[mode] = cache, evaluation, evaluation.measures(cache["original"].numpy())
    objective = CometObjective(original, weights, score_fn, device)
    batches = training_batches(train, running.batch_size, config.seed)
    saver = CometModelSaver(base, out, objective, splits, anchors, running.valid_batch_size)
    return deepcopy(original).float().requires_grad_(True), vocabs, objective, batches, development, saver


class CometModelSaver:
    """Export the WMT25-selected head with its original frozen checkpoint."""

    def __init__(self, base, out, objective, splits, anchors, batch_size):
        self.base = base
        self.out = out
        self.objective = objective
        self.splits = splits
        self.anchors = anchors
        self.batch_size = batch_size

    def save(self, step, moving_average=None):
        if self.objective.best is None:
            raise ValueError(f"No COMET validation result available after step {step}")
        _, step, state = self.objective.best
        tuned = self.objective.inference
        tuned.load_state_dict(state)
        self._export(step, tuned, state)

    def _export(self, step, tuned, state):
        weights, device, score_fn = self.objective.weights, self.objective.device, self.objective.score_fn
        holdout = {}
        expected = {}
        inputs = {}
        for domain in ("news", "software"):
            holdout[domain] = {}
            for mode, (cache, rows) in self.splits[domain].items():
                values = predict(tuned, cache, weights, device, score_fn).numpy()
                evaluation = Evaluation(rows)
                m = dict(
                    rows=len(rows),
                    original=evaluation.measures(cache["original"].numpy()),
                    tuned=evaluation.measures(values),
                )
                if mode == "qe":
                    m["human_median"] = {
                        "original": float(np.median(self.anchors[domain]["original"].numpy())),
                        "tuned": float(
                            np.median(predict(tuned, self.anchors[domain], weights, device, score_fn).numpy())
                        ),
                    }
                holdout[domain][mode] = m
                if domain == "news":
                    inputs[mode], expected[mode] = rows, values
        if device.type == "cuda":
            torch.cuda.empty_cache()
        selected = self.out / "selected"
        save_model(self.base, selected, state)
        checked = verify(selected, inputs, expected, self.batch_size, device)
        summary = dict(selected_update=step, holdout=holdout, native_verification=checked)
        (self.out / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")
        logger.info("COMET checkpoint selected at step %d. Eole scorer saved to %s", step, selected)
