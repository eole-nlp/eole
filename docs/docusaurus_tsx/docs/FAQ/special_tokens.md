# What special tokens are used?

There are 4 main special tokens:
- BOS for "beginning of sentence";
- PAD for "padding";
- EOS for "end of sentence";
- UNK for "unknown".

## Special tokens actually used

Depending on the context, these tokens can take various values:

1. Default behaviour, training from scratch

Some default values are defined as [constants](https://github.com/eole-nlp/eole/blob/main/eole/constants.py) for the project:
```python
class DefaultTokens(object):
    PAD = "<blank>"
    BOS = "<s>"
    EOS = "</s>"
    UNK = "<unk>"
```

2. Retrieving a pretrained model from HF

The converter retrieves special tokens from the checkpoint configuration and
tokenizer metadata, including `special_tokens_map.json` when present.

3. Custom behaviour

In any case, these tokens can be overridden via the ad-hoc configuration settings:
- `bos_token`
- `pad_token`
- `eos_token`
- `unk_token`

## Special tokens behaviour in Eole

Encoder–decoder training prepends the configured `decoder_start_token` to the
target and appends EOS. Decoder-only training uses the same start setting on
the input and predicts a shifted token sequence ending in EOS. The start token
defaults to BOS for a model trained from scratch, but can be another token or
empty for a converted checkpoint.

For example, NLLB-200 uses EOS as its decoder start token. Preserve the converted
checkpoint's tokenizer, saved vocabulary, and special-token configuration when
fine-tuning NLLB, Llama, or another pretrained family.
