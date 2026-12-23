"""Conditional likelihoods for unpadded decoder-only prompt/response pairs."""

import torch
from torch.nn.utils.rnn import pad_sequence


def score_completions(model, prompts, responses, pad, *, entropy=False, exclude_pad=False):
    """Score all response tokens including any supplied EOS. Never synthesize a stop."""
    if not prompts or len(prompts) != len(responses):
        raise ValueError("Expected paired prompts and responses")
    for row in [*prompts, *responses]:
        if row.ndim != 1 or not row.numel() or row.eq(pad).any():
            raise ValueError("Expected nonempty unpadded token vectors")
    joined = [torch.cat((p, r)) for p, r in zip(prompts, responses)]
    lengths = torch.tensor([len(x) - 1 for x in joined], device=joined[0].device)
    inputs = pad_sequence([x[:-1] for x in joined], batch_first=True, padding_value=pad)
    hidden, _, _ = model(inputs, None, lengths)
    # Project only positions predicting a response, starting at the last prompt token.
    states = pad_sequence(
        [h[len(p) - 1 : len(p) + len(r) - 1] for h, p, r in zip(hidden, prompts, responses)], batch_first=True
    )
    labels = pad_sequence(responses, batch_first=True, padding_value=pad)
    mask = labels.ne(pad)
    logits = model.generator(states).float()
    if exclude_pad:
        logits[..., pad] = -torch.inf
    logp = logits.log_softmax(-1)
    tokens = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1).masked_fill(~mask, 0)
    result = dict(token_log_probs=tokens, padding_mask=mask, sequence_log_probs=tokens.sum(-1))
    if entropy:
        result["entropy"] = -(logp.exp() * logp.masked_fill(logp.isneginf(), 0)).sum(-1).masked_fill(~mask, 0)
    return result
