import ast
import os
from typing import Dict, List, Literal
from pydantic import Field, field_validator, model_validator
from pydantic import create_model

from eole import constants
from eole.utils.logging import logger
from eole.transforms import AVAILABLE_TRANSFORMS
from eole.config.config import Config


class BaseVocabConfig(Config):
    src_vocab: str | None = Field(
        description="Path to src (or shared) vocabulary file. " "Format: one <word> or <word>\t<count> per line."
    )
    tgt_vocab: str | None = Field(
        default=None,
        description="Path to tgt vocabulary file. Format: one <word> or <word>\t<count> per line.",
    )
    share_vocab: bool = Field(default=False, description="Share source and target vocabulary.")
    decoder_start_token: str = Field(
        default=constants.DefaultTokens.BOS,
        description="Default decoder start token. For most models it is <s> = BOS. "
        "Some fairseq models require </s>.",
    )
    bos_token: str | None = Field(
        default=constants.DefaultTokens.BOS,
        description="Token marking the beginning of a sequence.",
    )
    eos_token: str | None = Field(
        default=constants.DefaultTokens.EOS,
        description="Token marking the end of a sequence.",
    )
    unk_token: str | None = Field(
        default=constants.DefaultTokens.UNK,
        description="Token that represents words missing from the vocabulary.",
    )
    pad_token: str | None = Field(
        default=constants.DefaultTokens.PAD,
        description="Token used to pad sequences to a common length.",
    )
    # pre trained embeddings stuff, might be put elsewhere
    both_embeddings: str | None = Field(
        default=None,
        description="Path to the embeddings file to use for both source and target tokens.",
    )
    src_embeddings: str | None = Field(
        default=None,
        description="Path to the embeddings file to use for source tokens.",
    )
    tgt_embeddings: str | None = Field(
        default=None,
        description="Path to the embeddings file to use for target tokens.",
    )
    embeddings_type: Literal["GloVe", "word2vec"] | None = Field(default=None, description="Type of embeddings file.")


class VocabConfig(BaseVocabConfig):
    src_vocab_size: int = Field(default=32768, description="Maximum size of the source vocabulary.")
    tgt_vocab_size: int = Field(default=32768, description="Maximum size of the target vocabulary.")
    vocab_size_multiple: int = Field(
        default=8,
        description="Make the vocabulary size a multiple of this value. " "(Adds dummy tokens if needed.)",
    )
    src_words_min_frequency: int = Field(default=0, description="Discard source words with lower frequency.")
    tgt_words_min_frequency: int = Field(default=0, description="Discard target words with lower frequency.")


class Dataset(Config):
    name: str | None = Field(default=None, description="Name of this corpus. Defaults to its key in ``data``.")
    weight: int | None = Field(
        default=1,
        description="Weight of this corpus when examples are sampled across the training corpora.",
    )
    transforms: List[str] | None = Field(
        default=None,
        description="Transforms applied to this corpus, overriding the top-level ``transforms`` list.",
    )
    path_src: str | None = Field(
        default=None,
        description="Path to the source file: a single file, or a ``hf://`` dataset field.",
    )
    path_tgt: str | None = Field(
        default=None,
        description="Path to the target file: a single file, or a ``hf://`` dataset field.",
    )
    path_sco: str | None = Field(
        default=None,
        description="Path to a per-line score file, used to weight or score the examples.",
    )
    path_txt: str | None = Field(
        default=None,
        description="Path to a plain-text corpus, used as monolingual data with no target side.",
    )
    path_align: str | None = Field(
        default=None,
        description="Path to a word-alignment file. Leave a line blank to train that pair without alignment loss.",
    )
    # settings forwarded to the transforms, per corpus
    src_prefix: str | None = Field(default=None, description="String prepended to every source example.")
    tgt_prefix: str | None = Field(default=None, description="String prepended to every target example.")
    src_suffix: str | None = Field(default=None, description="String appended to every source example.")
    tgt_suffix: str | None = Field(default=None, description="String appended to every target example.")
    src_lang: str | None = Field(
        default=None,
        description="Source language code, used by the normalize and language-identification transforms.",
    )
    tgt_lang: str | None = Field(
        default=None,
        description="Target language code, used by the normalize and language-identification transforms.",
    )
    penn: bool | None = Field(default=True, description="Apply Penn-treebank substitutions when normalizing.")
    norm_quote_commas: bool | None = Field(default=True, description="Normalize quotations and commas.")
    norm_numbers: bool | None = Field(default=True, description="Normalize numbers.")
    pre_replace_unicode_punct: bool | None = Field(
        default=False,
        description="Replace Unicode punctuation before tokenization.",
    )
    post_remove_control_chars: bool | None = Field(
        default=False,
        description="Remove control characters after normalization.",
    )
    src_eq_tgt: bool | None = Field(default=True, description="Drop examples whose source and target are identical.")
    same_char: bool | None = Field(
        default=True,
        description="Drop examples where the same character repeats more than four times.",
    )
    same_word: bool | None = Field(
        default=True,
        description="Drop examples where the same word repeats more than three times.",
    )
    scripts_ok: List[str] | None = Field(
        default=["Latin", "Common"],
        description="Unicode scripts accepted in an example (e.g. Latin, Common).",
    )
    scripts_nok: List[str] | None = Field(default=[], description="Unicode scripts rejected in an example.")
    src_tgt_ratio: float | None = Field(
        default=2,
        description="Maximum source/target length ratio; examples further apart are dropped.",
    )
    avg_tok_min: float | None = Field(
        default=3,
        description="Minimum average token length for an example to be kept.",
    )
    avg_tok_max: float | None = Field(
        default=20,
        description="Maximum average token length for an example to be kept.",
    )
    lang_id: List[str] | None = Field(
        default=["en", "fr"],
        description="Languages accepted by the language-identification filter.",
    )


# add all opts from all transforms (like in eole.opts._add_transform_opt)
# maybe we want to restrict to the transforms actually used here to prevent overcrowding the config

# nested way of storing transform configs, for clarity
transforms_configs = {}
for name, transform_cls in AVAILABLE_TRANSFORMS.items():
    if hasattr(transform_cls, "config_model"):
        docstring = (transform_cls.__doc__ or "").strip().splitlines()
        transforms_configs[name] = (
            transform_cls.config_model,
            Field(
                default_factory=transform_cls.config_model,
                description=docstring[0] if docstring else f"Settings of the {name} transform.",
            ),
        )


NestedAllTransformsConfig = create_model(
    "NestedAllTransformsConfig",
    __base__=(Config,),
    **transforms_configs,
)


class CorpusReadingConfig(Config):
    """Options that control how corpora are read.

    Shared by every config that iterates over data (training, vocabulary building and
    inference) so that their behaviour cannot drift apart.
    """

    skip_empty_level: Literal["silent", "warning", "error"] = Field(
        default="warning",
        description="Logging level when encountering empty examples. "
        "(silent: silently ignore/skip empty examples, "
        "warning: warn when ignoring/skipping empty examples, "
        "error: raise an error and stop execution when any empty example)",
    )


class DataConfig(CorpusReadingConfig, VocabConfig):  # , AllTransformsConfig):
    data: Dict[str, Dataset] | None = Field(
        description="All datasets and their specifications. See ``examples/*.yaml`` for further details."
    )
    transforms: List[str] = Field(
        default=[],
        description="Default transform pipeline to apply to data. "
        "Can be specified in each corpus of data to override.",
    )  # this should be validated against AVAILABLE_TRANSFORMS.keys() (Enum ?)
    transforms_configs: NestedAllTransformsConfig | None = Field(
        default_factory=NestedAllTransformsConfig,
        description="Settings of each transform, keyed by transform name.",
    )
    _all_transforms: List[str]
    # NameError: Fields must not use names with leading underscores
    # _all_transforms: List[str] = Field(
    #     default=None,
    #     description="Dummy field, programmatically deduced from "
    #                 "general and corpus-specific transforms."
    # )  # might be a cleaner way to do this
    n_sample: int = Field(
        default=0,
        description="Stop after saving this many transformed samples per corpus (0: do not sample). "
        "Set to -1 to use the full corpora.",
    )
    save_data: str | None = Field(
        default=None,
        description="Output base path for objects that will be saved " "(vocab, transforms, embeddings, ...)",
    )  # "required" depending on build_vocab_only originally
    overwrite: bool = Field(default=False, description="Overwrite existing objects if any.")

    @field_validator("transforms_configs", mode="before")
    @classmethod
    def _str_to_dict(cls, v) -> Dict:
        if isinstance(v, str):
            if v == "None":
                return None  # not sure about this patch to allow forcing encoder/decoder to None (e.g. LM) # noqa: E501
            try:
                w = ast.literal_eval(v)
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f"Invalid literal value: {v!r}") from exc
            return w
        return v

    def _get_all_transform(self):
        # might be good to rename at some point
        all_transforms = set(self.transforms)
        if self.data is not None:
            for cname, corpus in self.data.items():
                _transforms = set(corpus.transforms)
                if len(_transforms) != 0:
                    all_transforms.update(_transforms)
        if hasattr(self, "model") and getattr(getattr(self.model, "decoder", None), "lambda_align", 0.0) > 0.0:
            if not all_transforms.isdisjoint({"sentencepiece", "bpe", "onmt_tokenize"}):
                raise ValueError("lambda_align is not compatible with" " on-the-fly tokenization.")
            if not all_transforms.isdisjoint({"tokendrop", "prefix", "bart"}):
                raise ValueError("lambda_align is not compatible yet with" " potentiel token deletion/addition.")
        self._all_transform = all_transforms

    def _validate_vocab_config(self, build_vocab_only=False):
        if build_vocab_only:
            if not self.share_vocab and not self.tgt_vocab:
                raise ValueError("-tgt_vocab is required if not -share_vocab.")
            return
        # validation when train:
        self.__class__._validate_file(self.src_vocab, info="src vocab")
        if not self.share_vocab:
            self.__class__._validate_file(self.tgt_vocab, info="tgt vocab")

        # Check embeddings stuff
        if self.both_embeddings is not None and (self.src_embeddings is not None or self.tgt_embeddings is not None):
            raise ValueError("You don't need -src_embeddings or -tgt_embeddings if -both_embeddings is set.")

        if any(
            [
                self.both_embeddings is not None,
                self.src_embeddings is not None,
                self.tgt_embeddings is not None,
            ]
        ):
            if self.embeddings_type is None:
                raise ValueError("You need to specify an -embeddings_type!")
            if not self.save_data:
                raise ValueError("-save_data should be set if use pretrained embeddings.")

    @staticmethod
    def _validate_file(file_path, info):
        """Check `file_path` is valid or raise `IOError`."""
        if file_path == "dummy" or file_path.startswith("hf://"):
            # hack to allow creating objects with required fields
            pass
        elif not os.path.isfile(file_path):
            raise IOError(f"Please check path of your {info} file! ({file_path})")

    def _validate_data(self):
        """Parse corpora specified in data field of YAML file."""
        default_transforms = self.transforms
        if len(default_transforms) != 0 and len(self.data) > 0:
            # 0 datasets means we're loading a converted model
            logger.info(f"Default transforms (might be overridden downstream): {default_transforms}.")

        corpora = self.data

        for cname, corpus in corpora.items():
            # Check Transforms
            _transforms = corpus.transforms
            if _transforms is None:
                logger.info(f"Missing transforms field for {cname} data, " f"set to default: {default_transforms}.")
                corpus.transforms = default_transforms
            # Check path
            if corpus.path_src is None and corpus.path_txt is None:
                raise ValueError(
                    f"Corpus {cname} `path_src` or `path_txt` is required."
                    "Additionally, `path_tgt` is required for non language"
                    " modeling tasks."
                )
            elif corpus.path_src is not None:
                self.__class__._validate_file(corpus.path_src, info=f"{cname}/path_src")
                if corpus.path_tgt is None:
                    logger.debug("path_tgt is None, it should be set unless the task" " is language modeling")
                    corpora[cname] = corpus
                else:
                    self.__class__._validate_file(corpus.path_tgt, info=f"{cname}/path_tgt")
            if corpus.path_align is None:
                if hasattr(self, "model") and getattr(getattr(self.model, "decoder", None), "lambda_align", 0.0) > 0.0:
                    raise ValueError(f"Corpus {cname} alignment file path are " "required when lambda_align > 0.0")
                corpus.path_align = None
            else:
                self.__class__._validate_file(corpus.path_align, info=f"{cname}/path_align")
            # Check weight
            if corpus.weight is None:
                if cname != constants.CorpusName.VALID:
                    logger.warning(f"Corpus {cname}'s weight should be given." " We default it to 1 for you.")
                corpus.weight = 1
        if len(corpora) > 0:
            logger.info(f"Parsed {len(corpora)} corpora from -data.")
        # self.data = corpora
        self.__dict__["data"] = corpora  # skip validation to avoid recursion error

    # @model_validator(mode="after")
    # This needs to be called only after the config is fully up to date,
    # to prevent setting and keeping some unwanted values
    # (e.g. transforms [] for datasets)
    def _validate_data_config(self, build_vocab_only=False):
        if self.data is not None:  # patch to allow None data
            self._validate_data()
        self._get_all_transform()
        # this is manually triggered where needed, to allow instanciation of
        # TrainConfig without existing files (e.g. inference)
        # self._validate_vocab_config(build_vocab_only=build_vocab_only)
        return self

    @model_validator(mode="after")
    def _maybe_set_huggingface_model(self):
        if getattr(self, "model", None) is None:
            return self
        if self.model.huggingface_model is not None:
            if hasattr(self.transforms_configs, "huggingface_tokenize"):
                self.transforms_configs.huggingface_tokenize.huggingface_model = self.model.huggingface_model
        return self
