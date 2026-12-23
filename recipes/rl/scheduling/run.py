"""One-token meeting scheduling with the Eole Qwen3.5 text decoder."""

import argparse
import itertools
import json
import random
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F
from safetensors.torch import save_file, load_file

from eole.models.model_saver import get_metadata
from eole.models.registry import get_model_class
from eole.inputters.inputter import dict_to_vocabs
from eole.training.grpo import advantages, clipped_loss

SLOTS = "ABCDEFGHIJKLMNOP"
BATCH = 32


def examples(single=False, crowded=False):
    """Hold out entire busy-slot unions, including all possible list permutations."""
    rng = random.Random(9201)
    unions = list(itertools.combinations(range(16), 12 if crowded else (10 if single else 8)))
    rng.shuffle(unions)
    for busy in unions:
        order = rng.sample(busy, len(busy))

        def show(entries):
            return " ".join(SLOTS[j] for j in rng.sample(entries, 6))

        prompt = (
            "Choose one meeting slot free for both people. Slots: "
            + " ".join(SLOTS)
            + "\nAlice busy: "
            + show(order[:6])
            + "\nBob busy: "
            + show(order[-6:])
            + "\nFree slot:"
        )
        valid = [j not in busy for j in range(16)]
        if not single:
            prompt = prompt.replace(
                "Choose one meeting slot free for both people.",
                "Book two consecutive slots free for both people. Give the first slot.",
            ).replace("Free slot:", "Start slot:")
            valid = [a and b for a, b in zip(valid, valid[1:])]
            if sum(valid) < (1 if crowded else 2):
                continue
        yield prompt, valid, rng.choice([j for j in range(len(valid)) if valid[j]])


def load(path):
    meta = get_metadata(str(path))
    cfg = meta["config"]
    opts = cfg.training.model_copy(
        update=dict(
            train_from=str(path), compute_dtype=torch.bfloat16, use_amp=False, dropout=[0.0], attention_dropout=[0.0]
        )
    )
    model = get_model_class(cfg.model).for_training(cfg.model, dict_to_vocabs(meta["vocab"]), opts, meta, device_id=0)
    model.requires_grad_(False).eval()
    model.decoder.requires_grad_(True)
    return model


def run(args):
    torch.manual_seed(args.seed)
    model = load(args.base)
    tok = Tokenizer.from_file(str(args.base / "tokenizer.json"))
    labels = [tok.encode(" " + s, add_special_tokens=False).ids for s in (SLOTS if args.single else SLOTS[:-1])]
    if any(len(x) != 1 for x in labels) or len({x[0] for x in labels}) != len(labels):
        raise ValueError("Each slot must map to a distinct single token")
    head = model.generator.weight[[x[0] for x in labels]].detach()
    data = list(itertools.islice(examples(args.single), 4864))
    if not args.single and not args.pilot:
        data.extend(examples(crowded=True))
    prompts, mask, target = zip(*data)
    ids = torch.tensor([tok.encode(p, add_special_tokens=False).ids for p in prompts], device="cuda")
    mask = torch.tensor(mask, device="cuda")
    target = torch.tensor(target, device="cuda")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.mode}-{args.seed}"
    if args.pilot:
        suffix += f"-lr{args.lr:g}"

    def policy(idx):
        x = ids[idx]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _, _ = model(x, x, x.new_full((len(x),), x.size(1)))
            logits = F.linear(h[:, -1], head)
        return logits.float().log_softmax(-1)

    @torch.no_grad()
    def evaluate(name, split, idx):
        lp = torch.cat([policy(batch) for batch in idx.split(BATCH)])
        preds = lp.argmax(1)
        hits = mask[idx].gather(1, preds[:, None]).flatten()
        result = dict(
            valid_mass=(lp.exp() * mask[idx]).sum(1).tolist(),
            hit=hits.tolist(),
            choice=preds.tolist(),
            accuracy=hits.float().mean().item(),
            mass=(lp.exp() * mask[idx]).sum(1).mean().item(),
        )
        print(name, split, result["accuracy"], result["mass"], flush=True)
        (out / f"{name}-{split}.json").write_text(json.dumps(result))
        if split == "test" and len(ids) > 4864:
            evaluate(name, "crowded", torch.arange(4864, len(ids)))

    dev = torch.arange(2560, 2816)
    test = torch.arange(2816, 4864)
    if args.mode == "warm":
        evaluate("base", "dev", dev)
        evaluate("base", "test", test)
        order = torch.arange(512)
    else:
        model.decoder.load_state_dict(load_file(out / "warm.safetensors"))
        order = torch.randperm(2048, generator=torch.Generator().manual_seed(args.seed)) + 512
    params = list(model.decoder.parameters())
    masters = [p.detach().float().clone().requires_grad_() for p in params]
    opt = torch.optim.AdamW(masters, lr=args.lr, weight_decay=0.0, fused=True)
    start = time.monotonic()
    for i, idx in enumerate(order.split(BATCH)):
        if args.mode in ("grpo", "filtered"):
            with torch.no_grad():
                old = policy(idx)
                draws = torch.multinomial(old.exp(), 8, replacement=True)
                valid = mask[idx].gather(1, draws)
                if args.mode == "filtered":
                    keep = valid.any(1)
                    # First accepted draw is uniform among successes by exchangeability.
                    accepted = draws.gather(1, valid.long().argmax(1, keepdim=True)).flatten()
                    if not keep.any():
                        continue
                adv = advantages(valid, 8)
                behavior = old.gather(1, draws).reshape(-1, 1)
        for _ in range(1 if args.mode == "warm" else 2):
            model.zero_grad(set_to_none=True)
            opt.zero_grad(set_to_none=True)
            lp = policy(idx)
            if args.mode == "grpo":
                current = lp.gather(1, draws).reshape(-1, 1)
                loss = clipped_loss(current, behavior, torch.ones_like(current, dtype=torch.bool), adv, 0.2)
            elif args.mode == "filtered":
                loss = F.nll_loss(lp[keep], accepted[keep])
            elif args.mode == "all":
                loss = -((lp * mask[idx]).sum(1) / mask[idx].sum(1)).mean()
            else:
                loss = F.nll_loss(lp, target[idx])
            loss.backward()
            if i == 0 and any(p.grad is None for p in model.decoder.parameters()):
                raise RuntimeError("Missing decoder gradients")
            for p, m in zip(params, masters):
                m.grad = p.grad.float()
            torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_copy_(params, masters)
        if i % 8 == 0:
            print(i, loss.item(), time.monotonic() - start, flush=True)
    print("seconds", time.monotonic() - start, flush=True)
    evaluate(suffix, "dev", dev)
    if not args.pilot:
        evaluate(suffix, "test", test)
        if args.mode == "warm" or args.seed == 11:
            save_file(
                model.decoder.state_dict(),
                out / ("warm.safetensors" if args.mode == "warm" else suffix + ".safetensors"),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=["warm", "sft", "all", "grpo", "filtered"])
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    run(parser.parse_args())
