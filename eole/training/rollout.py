"""Full-prefix sampling for text decoder policies."""

import torch


@torch.no_grad()
def generate(model, prompt, pad, eos, limit, greedy=False):
    if limit < 1:
        raise ValueError("Expected positive generation length")
    ids = prompt
    for _ in range(limit):
        hidden, _, _ = model(ids[None], None, ids.new_tensor([len(ids)]))
        logits = model.generator(hidden[0, -1:]).float()
        logits[:, pad] = -torch.inf
        token = logits.argmax(-1) if greedy else torch.multinomial(logits.softmax(-1), 1).flatten()
        ids = torch.cat((ids, token))
        if token.item() == eos:
            break
    return ids[len(prompt) :]


def split_examples(batch, pad):
    """SFT completion masks begin at the last prompt position after shifting."""
    prompts, refs = [], []
    for x, y in zip(batch["src"], batch["tgt"]):
        active = y.ne(pad).nonzero().flatten()
        if not len(active) or int(active[-1] - active[0]) + 1 != len(active):
            raise ValueError("Expected contiguous final completion labels")
        prompts.append(x[: int(active[0]) + 1])
        refs.append(y[active])
    return prompts, refs


@torch.no_grad()
def cached_group(model, prompt, count, pad, eos, limit, greedy=False):
    """One shared prompt or a batch of left-padded prompts. Retain the actual sampled log probabilities through EOS."""
    decoder = model.decoder
    if count < 1 or limit < 1 or decoder.cache_seqlens is not None:
        raise ValueError("Expected positive rollout dimensions and an idle decoder")
    ids = prompt.expand(count, -1).contiguous()
    prefix_length = ids.size(1)
    tokens = []
    scores = []
    done = torch.zeros(count, dtype=torch.bool, device=ids.device)
    try:
        for index in range(limit):
            if index == 0:
                decoder._init_cache(model.tgt_emb(ids), ids.eq(pad).unsqueeze(1))
            elif index == 1:
                decoder._extend_cache(threshold=limit, addzeros=limit)
            hidden, _, _ = model(
                ids, None, ids.new_full((count,), ids.size(1)), step=0 if not index else prefix_length + index - 1
            )
            logits = model.generator(hidden[:, -1]).float()
            logits[:, pad] = -torch.inf
            lp = logits.log_softmax(-1)
            ids = lp.argmax(-1, keepdim=True) if greedy else torch.multinomial(lp.exp(), 1)
            scores.append(lp.gather(1, ids))
            tokens.append(ids)
            done |= ids[:, 0].eq(eos)
            if done.all():
                break
    finally:
        decoder._disable_cache()
    result = torch.cat(tokens, 1)
    logp = torch.cat(scores, 1)
    ends = result.eq(eos)
    lengths = torch.where(ends.any(1), ends.int().argmax(1) + 1, result.size(1)).tolist()
    return [(row[:n], score[:n]) for row, score, n in zip(result, logp, lengths)]
