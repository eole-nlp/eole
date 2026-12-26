"""Opt-in sequential SFT conversations for reproducible decoder training."""

import json

from eole.constants import CorpusTask, ModelType
from eole.inputters.text_utils import Numericalizer, clean_example, tensorify
from eole.training.ordered import OrderedJSONL


class OrderedPrompts(OrderedJSONL):
    kind = "conversation"

    def __init__(self, context, name, device):
        config = context.config
        running = config.training
        spec = config.data[name]
        if spec.path_tgt or (spec.transforms or config.transforms) != ["sft_tokenize"]:
            raise ValueError("Ordered training requires JSONL conversations with only sft_tokenize")
        train = name == "train"
        super().__init__(
            spec.path_src, running.batch_size if train else running.valid_batch_size, train and not running.single_pass
        )
        self.name = name
        self.vocabs = context.vocabs
        self.transform = context.transforms["sft_tokenize"]
        self.device = device
        self.numericalize = Numericalizer(
            self.vocabs, ModelType.DECODER, CorpusTask.TRAIN if train else CorpusTask.VALID
        )

    def record(self, line, number):
        row = self.transform.apply(dict(src=json.loads(line), cid=self.name), is_train=self.name == "train")
        row["cid_line_number"] = number - 1
        return self.numericalize(clean_example(row)), number - 1

    def collate(self, batch):
        return tensorify(self.vocabs, batch, self.device)


def ordered_prompts(context, model):
    if not model.is_decoder_only:
        raise ValueError("Ordered conversations require a decoder-only model")
    data = context.config.data
    if "train" not in data or set(data) - {"train", "valid"}:
        raise ValueError("Ordered training requires train and optional valid files")
    device = next(model.parameters()).device
    return OrderedPrompts(context, "train", device), (
        OrderedPrompts(context, "valid", device) if "valid" in data else None
    )
