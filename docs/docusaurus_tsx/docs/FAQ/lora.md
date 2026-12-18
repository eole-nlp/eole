# How to use LoRA and quantization to finetune a big model?

Cf paper: [LoRA](https://arxiv.org/abs/2106.09685)

LoRA is a mechanism that helps to finetune bigger models on a single GPU card by limiting the amount of VRAM needed.
LoRA trains low-rank adapters while keeping the base weights frozen, which reduces optimizer memory.

Set `training.train_from` to a model (for instance NLLB-200 3.3B) and use the following options:

* `lora_layers: ['linear_values', 'linear_query']` these are the two layers of the Self-Attention module the paper recommends to make trainable.
* `lora_rank: 2`
* `lora_dropout: 0.1` or any value you can test
* `lora_alpha: 1` or any value you can test
* `lora_embedding: true` makes Embeddings LoRA compatible, hence trainable in the case you use `update_vocab: true` or if you want to finetune Embeddings as well.

For a bitsandbytes NF4 fine-tune, set `training.quant_type: bnb_NF4` and
`training.quant_layers` for the supported projections you want to quantize.
Layer names depend on the architecture. Use the
[Qwen LoRA recipe](../../../../recipes/finetuning/README.md) for a working
adapter run and the [Pixtral fine-tuning recipe](../../../../recipes/pixtral/README.md#finetuning) for
a concrete NF4 setup.
