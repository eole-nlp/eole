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
