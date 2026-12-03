"""Fit a native COMET sentence-score head using human rankings and scalar targets."""

from collections import defaultdict
from copy import deepcopy
from itertools import combinations
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import unicodedata

import numpy as np
from safetensors.torch import load_file, save_file
from scipy.stats import rankdata
import sentencepiece as spm
import torch
from torch.nn import functional as F

from eole.config.run import TrainConfig
from eole.models.model import EncoderScoringModel
from eole.utils.comet_scorer import (
    build_comet_sentencepiece_transform,
    encode_comet_texts_to_ids,
    encode_comet_texts_to_ids_and_offsets,
)
from eole.utils.logging import logger

EOS_TOKEN = "</s>"


def read(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def key(row):
    return row["lp"], row["doc"], row["segment"], row["system"]


def make_sp(path):
    sp = spm.SentencePieceProcessor()
    sp.Load(str(path))
    return sp


def tokenize(sp, text):
    """Replicates Eole's SentencePieceTransform._tokenize (splits on EOS)."""
    parts = re.split("(" + re.escape(EOS_TOKEN) + ")", text)
    tokens = []
    for part in parts:
        if not part:
            continue
        if part == EOS_TOKEN:
            tokens.append(EOS_TOKEN)
        else:
            tokens.extend(sp.encode(part, out_type=str))
    return tokens


class KiwiTokenizer:
    def __init__(self, base, model):
        self.max_length = model.max_positions
        self.vocab = model.vocabs["src"]
        self.bos, self.eos = model.bos_id, model.eos_id
        self.sp = make_sp(base / "sentencepiece.bpe.model")

    def row_segments(self, row):
        cap = self.max_length - 4
        mt = [self.bos] + self.vocab(tokenize(self.sp, row["mt"])[:cap]) + [self.eos]
        src = [self.bos] + self.vocab(tokenize(self.sp, row["src"])[:cap]) + [self.eos]
        return mt, src


def encode(rows, model, tokenizer):
    mt = encode_comet_texts_to_ids_and_offsets([row["mt"] for row in rows], tokenizer, model)
    src = encode_comet_texts_to_ids([row["src"] for row in rows], tokenizer, model)
    result = []
    for row, source, target in zip(rows, src, mt):
        item = dict(mt_ids=target["ids"], mt_offsets=target["offsets"], mt_text=row["mt"], src_ids=source)
        if "decode_token_ids" in target:
            item["decode_token_ids"] = target["decode_token_ids"]
        result.append(item)
    return result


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
        for start in range(0, len(cache["ids"]), 256):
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


def choose_pairs(pool, count, device):
    cohorts = torch.randint(len(pool), (count,)).tolist()
    return torch.stack([pool[i][torch.randint(len(pool[i]), ()).item()] for i in cohorts]).to(device)


def train_candidate(original, training, dev, weights, device, score_fn, config):
    running = config.training
    torch.manual_seed(config.seed)
    head = deepcopy(original).float().train()
    inference = deepcopy(original)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=running.learning_rate,
        betas=(running.adam_beta1, running.adam_beta2),
        eps=running.adam_eps,
        weight_decay=running.weight_decay,
    )
    pair_count = running.batch_size
    scalar_count = 2 * pair_count
    for step in range(1, running.train_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for cache, same, cross in training.values():
            same_ids, cross_ids = [choose_pairs(pool, pair_count, device).flatten() for pool in (same, cross)]
            scalar_ids = torch.randint(len(cache["ids"]), (scalar_count,), device=device)
            indices = torch.cat((same_ids, cross_ids, scalar_ids))
            scores = score_fn(head, cache["features"][indices], cache["penalty"][indices], weights)
            same_scores, cross_scores, _ = scores.split((scalar_count, scalar_count, scalar_count))

            def ranking_loss(values):
                preferred, other = values.reshape(-1, 2).unbind(1)
                return F.softplus((other - preferred) / 0.12).mean()

            raw = head(cache["features"][scalar_ids]).squeeze(-1)
            targets = cache["target"][scalar_ids, None].expand_as(raw)
            loss = 0.65 * ranking_loss(same_scores) + 0.35 * ranking_loss(cross_scores)
            loss += 0.5 * F.mse_loss(raw, targets)
            (loss / len(training)).backward()
        if running.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(head.parameters(), running.max_grad_norm)
        optimizer.step()
        if step not in (30, 60, 120, 240, 480, running.train_steps):
            continue
        inference.load_state_dict(head.state_dict())
        val = {
            mode: evaluation.measures(predict(inference, cache, weights, device, score_fn).numpy())
            for mode, (cache, _, evaluation) in dev.items()
        }
        state = {key: value.detach().cpu().clone() for key, value in inference.state_dict().items()}
        yield step, val, state


def kiwi_score(head, features, _penalty, _weights):
    return head(features[:, 0]).squeeze(-1).float()


def batches(scorer, rows, batch):
    encoded = [scorer.row_segments(row) for row in rows]
    order = sorted(range(len(rows)), key=lambda i: min(scorer.max_length, sum(map(len, encoded[i]))))
    for start in range(0, len(order), batch):
        locations = order[start : start + batch]
        yield locations, [dict(mt_ids=encoded[i][0], src_ids=encoded[i][1]) for i in locations]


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
    if model.class_identifier == "unified_metric":
        yield from batches(tokenizer, rows, batch_size)
        return
    prepared = encode(rows, model, tokenizer)
    if mode == "ref":
        refs = encode_comet_texts_to_ids([row["ref"] for row in rows], tokenizer, model)
        for item, ref in zip(prepared, refs, strict=True):
            item["ref_ids"] = ref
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
    views = []
    hook = model.estimator.register_forward_pre_hook(lambda module, args: views.append(args[0].detach()))
    dtype = next(model.estimator.parameters()).dtype
    try:
        for i, (indices, inputs) in enumerate(input_batches(mode, rows, model, tokenizer, batch_size)):
            views.clear()
            if model.class_identifier == "xcomet_metric":
                result = model.predict_xcomet(inputs)
                values[indices] = torch.tensor(result["scores"])
                penalty[indices] = torch.tensor(result["metadata"]["mqm_scores"])
            else:
                values[indices] = model.predict_scores(inputs).float()
            if len(views) != (3 if mode == "ref" else 1):
                raise ValueError(f"{mode}: unexpected number of native score views")
            if features is None:
                features = torch.empty((len(rows), len(views), views[0].shape[-1]), dtype=dtype)
            features[indices] = torch.stack(views, dim=1).to(device="cpu", dtype=dtype)
            if i % 128 == 0:
                logger.info("%s frozen features: %d / %d", mode, i * batch_size + len(indices), len(rows))
    finally:
        hook.remove()
    if features is None or not torch.isfinite(values).all():
        raise ValueError(f"{mode}: no native scores or non-finite scores")
    return dict(features=features, original=values, penalty=penalty, ids=list(range(len(rows))))


def cache_split(out, name, model, tokenizer, rows, modes, batch_size, base):
    result = {}
    weights = base / "model.00.safetensors"
    identity = weights.stat()
    device = next(model.parameters()).device
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    for mode in modes:
        subset = [r for r in rows if mode == "qe" or "ref" in r]
        digest = hashlib.sha256(json.dumps(subset, sort_keys=True).encode()).hexdigest()
        stamp = [
            digest,
            str(weights.resolve()),
            identity.st_size,
            identity.st_mtime_ns,
            batch_size,
            hardware,
            str(torch.__version__),
        ]
        path = out / f"{name}.{mode}.pt"
        if path.exists():
            cached = torch.load(path, weights_only=True)
            if cached.get("stamp") != stamp:
                raise ValueError(f"Stale COMET cache at {path}. Use a new training.model_path.")
        else:
            cached = capture(model, tokenizer, mode, subset, batch_size)
            cached["stamp"] = stamp
            temporary = path.with_suffix(".tmp")
            torch.save(cached, temporary)
            temporary.replace(path)
        result[mode] = cached, subset
    return result


def normalized_training(root, cached_modes, device):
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
        train_cache = {k: cache[k][keep].to(device) for k in ("features", "penalty", "original")}
        train_cache.update(
            ids=keep, target=torch.tensor([row.get("target", row["gold"] / 100) for row in subset], device=device)
        )
        result[mode] = train_cache, same, cross
        logger.info(
            "%s: %d training rows, %d same-source pairs, %d cross-source pairs",
            mode,
            len(subset),
            sum(map(len, same)),
            sum(map(len, cross)),
        )
    return result


def scorer_components(base, device, model=None):
    if model is None:
        model = EncoderScoringModel.from_model_dir(str(base), device, "fp16")
    if model.class_identifier == "xcomet_metric":
        return (
            model,
            build_comet_sentencepiece_transform(model, str(base)),
            ("qe", "ref"),
            model.score_weights,
            combined,
        )
    if model.class_identifier == "unified_metric" and model.input_segments == ["mt", "src"]:
        return model, KiwiTokenizer(base, model), ("qe",), None, kiwi_score
    raise ValueError("COMET training requires a native XCOMET or source+hypothesis Kiwi checkpoint")


def save_model(base, out, estimator):
    out.mkdir(exist_ok=True)
    name = "model.00.safetensors"
    state = load_file(str(base / name))
    for key, value in estimator.items():
        key = f"estimator.{key}"
        state[key] = value.to(state[key].dtype)
    temporary = out / "model.safetensors.tmp"
    save_file(state, str(temporary), metadata={"format": "pt"})
    temporary.replace(out / name)
    for asset in base.iterdir():
        if asset.is_file() and asset.name != name:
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


def train_comet(config: TrainConfig):
    running = config.training
    if (
        running.world_size != 1
        or len(running.gpu_ranks) > 1
        or running.optim != "adamw"
        or running.batch_type != "sents"
        or running.accum_count != [1]
        or running.decay_method != "none"
    ):
        raise ValueError(
            "Native COMET head training requires one device, AdamW, sentence batches, "
            "one accumulation step, and a constant learning rate"
        )
    if running.compute_dtype != torch.float16 or running.save_format != "safetensors":
        raise ValueError("Native COMET head training requires FP16 scoring and safetensors export")
    if min(running.train_steps, running.batch_size, running.valid_batch_size) < 1:
        raise ValueError("COMET training steps and batch sizes must be positive")
    device = torch.device("cuda", running.gpu_ranks[0]) if running.gpu_ranks else torch.device("cpu")
    if running.train_from is None:
        raise ValueError("COMET training requires training.train_from")
    root, base, out = map(Path, (running.comet_data, running.train_from, running.model_path))
    if (out / "selected").resolve() == base.resolve():
        raise ValueError("COMET output would overwrite the starting checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    features = out / "features"
    features.mkdir(exist_ok=True)
    model, tokenizer, modes, weights, score_fn = scorer_components(base, device)
    original = deepcopy(model.estimator).requires_grad_(True).eval()

    def prepare(name, rows, view_modes=modes):
        return cache_split(features, name, model, tokenizer, rows, view_modes, running.valid_batch_size, base)

    train_features = prepare("train", read(root / "grouped-data/train.jsonl"))
    splits = {name: prepare(name, read(root / "data" / f"{name}.jsonl")) for name in ("dev", "news", "software")}
    human, _ = human_anchors(root)
    anchors = {name: prepare(f"{name}-human", rows, ("qe",))["qe"][0] for name, rows in human.items()}
    del model, tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    train = normalized_training(root, train_features, device)
    del train_features
    development = {
        mode: (cache, rows, Evaluation(rows, mae_protocol="esa-merged"))
        for mode, (cache, rows) in splits["dev"].items()
    }
    baseline = {}
    for mode, (cache, _, evaluation) in development.items():
        scores = predict(original, cache, weights, device, score_fn).float()
        torch.testing.assert_close(scores, cache["original"], atol=0.002, rtol=0)
        baseline[mode] = evaluation.measures(cache["original"].numpy())
    best = None
    for step, validation, state in train_candidate(original, train, development, weights, device, score_fn, config):
        gains = [validation[m][metric] - baseline[m][metric] for m in modes for metric in ("preference", "spearman")]
        criterion = min(gains), float(np.mean(gains))
        logger.info("COMET step %d: minimum ranking gain %.5f, mean gain %.5f", step, *criterion)
        if best is None or criterion > best[0]:
            best = criterion, step, state
    _, step, state = best
    tuned = deepcopy(original)
    tuned.load_state_dict(state)
    holdout = {}
    expected = {}
    inputs = {}
    for domain in ("news", "software"):
        holdout[domain] = {}
        for mode, (cache, rows) in splits[domain].items():
            values = predict(tuned, cache, weights, device, score_fn).numpy()
            evaluation = Evaluation(rows)
            m = dict(
                rows=len(rows),
                original=evaluation.measures(cache["original"].numpy()),
                tuned=evaluation.measures(values),
            )
            if mode == "qe":
                m["human_median"] = {
                    "original": float(np.median(anchors[domain]["original"].numpy())),
                    "tuned": float(np.median(predict(tuned, anchors[domain], weights, device, score_fn).numpy())),
                }
            holdout[domain][mode] = m
            if domain == "news":
                inputs[mode], expected[mode] = rows, values
    del train, development, splits, anchors, original, tuned
    if device.type == "cuda":
        torch.cuda.empty_cache()
    selected = out / "selected"
    save_model(base, selected, state)
    checked = verify(selected, inputs, expected, running.valid_batch_size, device)
    summary = dict(selected_update=step, holdout=holdout, native_verification=checked)
    (out / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("COMET checkpoint selected at step %d. Eole scorer saved to %s", step, selected)
