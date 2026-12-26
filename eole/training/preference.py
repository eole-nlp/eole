"""Offline text preferences and vanilla reference-based DPO."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from eole.inputters.decoder_text import check_context, decoder_context, encode_prompt, encode_text
from eole.training.completion import score_completions
from eole.utils.statistics import Statistics
from eole.utils.logging import logger


def preference_loss(policy, reference, beta):
    chosen, rejected = (policy - reference.detach()).chunk(2)
    margin = beta * (chosen - rejected)
    return -F.logsigmoid(margin).sum(), margin.detach()


class Pairs:
    """Stream local JSONL in file order. Keep prompts identical for both answers."""

    def __init__(self, path, size, tokenizer, device, eos, spec, repeat, *, pad, context=None):
        self.path = Path(path)
        self.size = size
        self.tok = tokenizer
        self.device = device
        self.eos = eos
        self.spec = spec
        self.repeat = repeat
        self.pad = pad
        self.context = context

    def encode(self, row):
        prompt, chosen, rejected = (row[k] for k in ("prompt", "chosen", "rejected"))
        if not all(isinstance(x, str) and x.strip() for x in (prompt, chosen, rejected)) or chosen == rejected:
            raise ValueError("Expected a prompt and two different nonempty answers")

        p = encode_prompt(self.tok, prompt, self.pad, self.eos)
        c, r = (encode_text(self.tok, text, self.pad, self.eos) + [self.eos] for text in (chosen, rejected))
        width = max(len(c), len(r))
        if self.spec.max_completion_length and width > self.spec.max_completion_length:
            raise ValueError("Preference pair exceeds configured completion limit")
        check_context(len(p), width, self.spec.max_length, self.context)
        if c == r:
            raise ValueError("Tokenized answers must differ")
        return [torch.tensor(ids, device=self.device) for ids in (p, c, r)]

    def __iter__(self):
        while True:
            batch = []
            seen = False
            with self.path.open(encoding="utf-8") as file:
                for number, line in enumerate(file, 1):
                    if not line.strip():
                        continue
                    seen = True
                    try:
                        batch.append(self.encode(json.loads(line)))
                    except (ValueError, TypeError, KeyError) as exc:
                        raise ValueError(f"{self.path}:{number}: {exc}") from exc
                    if len(batch) == self.size:
                        yield dict(pairs=batch), 0
                        batch = []
            if not seen:
                raise ValueError("Empty preference file")
            if batch:
                yield dict(pairs=batch), 0
            if not self.repeat:
                break


class DPO:
    def __init__(self, config, model, reference, tokenizer, vocabs):
        self.reference = reference
        self.beta = config.training.dpo_beta
        self.pad = vocabs["tgt"][vocabs["specials"]["pad_token"]]
        self.eos = vocabs["tgt"][vocabs["specials"]["eos_token"]]
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device

    def datasets(self, config):
        if set(config.data) - {"train", "valid"} or "train" not in config.data:
            raise ValueError("Use train and optional valid preference files")

        if config.training.early_stopping > 0:
            if "valid" not in config.data or not config.data["valid"].path_src:
                raise ValueError("DPO early stopping requires a valid preference file")
            path = Path(config.data["valid"].path_src)
            with path.open(encoding="utf-8") as file:
                if not any(line.strip() for line in file):
                    raise ValueError(f"Empty DPO validation file: {path}")

        def pairs(name):
            spec = config.data[name]
            if spec.path_tgt:
                raise ValueError("Store both answers in the same preference JSONL")
            return Pairs(
                spec.path_src,
                config.training.batch_size,
                self.tokenizer,
                self.device,
                self.eos,
                config.transforms_configs.sft_tokenize,
                name == "train" and not config.training.single_pass,
                pad=self.pad,
                context=decoder_context(config),
            )

        return pairs("train"), pairs("valid") if "valid" in config.data else None

    def batch_size(self, batch):
        return len(batch["pairs"])

    def loss(self, model, batch):
        prompts, chosen, rejected = zip(*batch["pairs"])

        def score(m):
            return score_completions(m, prompts + prompts, chosen + rejected, self.pad)["sequence_log_probs"]

        with torch.no_grad():
            ref = score(self.reference)
        loss, gap = preference_loss(score(model), ref, self.beta)
        metrics = dict(
            preference_accuracy=gap.gt(0).float().mean().item(),
            reward_margin=gap.mean().item(),
            dpo_loss=loss.item() / len(gap),
        )
        return loss, Statistics(
            loss=loss.item(), n_sents=len(gap), loss_units=len(gap), n_batchs=1, computed_metrics=metrics
        )

    def validate(self, model, iterator, step):
        total = Statistics()
        for batch, _ in iterator:
            _, stats = self.loss(model, batch)
            total.update(stats)
        if not total.n_sents:
            raise ValueError("Empty DPO validation set")
        logger.info("DPO validation step %d: %s", step, total.computed_metrics)
        return total
