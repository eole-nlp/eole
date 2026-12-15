from eole.transforms import register_transform
from .transform import Transform, TransformConfig
from pydantic import Field
from typing import List
from eole.utils.logging import logger
import os
import urllib.request
import regex as re


class CleanConfig(TransformConfig):
    src_eq_tgt: bool | None = Field(default=False, description="Remove ex src==tgt")
    same_char: bool | None = Field(default=False, description="Remove ex with same char more than 4 times")
    same_word: bool | None = Field(default=False, description="Remove ex with same word more than 3 times")
    scripts_ok: List[str] | None = Field(
        default=["Latin", "Common"],
        description="list of unicodata scripts accepted",
    )
    scripts_nok: List[str] | None = Field(
        default=[],
        description="list of unicodata scripts not accepted",
    )
    src_tgt_ratio: float | None = Field(default=2.0, description="ratio between src and tgt")
    avg_tok_min: float | None = Field(default=3.0, description="average length of tokens min")
    avg_tok_max: float | None = Field(default=20.0, description="average length of tokens max")
    langid: List[str] | None = Field(default=[], description="list of languages accepted")


@register_transform(name="clean")
class CleanTransform(Transform):
    """
    Clean examples according to rules
    """

    config_model = CleanConfig

    def __init__(self, config):
        super().__init__(config)

    def _parse_config(self):
        self.src_eq_tgt = self.config.src_eq_tgt
        self.same_char = self.config.same_char
        self.same_word = self.config.same_word
        self.scripts_ok = self.config.scripts_ok
        self.scripts_nok = self.config.scripts_nok
        self.src_tgt_ratio = self.config.src_tgt_ratio
        self.avg_tok_min = self.config.avg_tok_min
        self.avg_tok_max = self.config.avg_tok_max
        self.langid = self.config.langid
        assert self.scripts_ok == [] or self.scripts_nok == [], "Choose either scripts to be included or excluded"

    # this whole logic could probably be improved
    @staticmethod
    def _get_param(corpus, param, def_val):
        """Get param string of a `corpus`."""
        if "clean" in getattr(corpus, "transforms", []):
            value = getattr(corpus, param, def_val)
            clean = value
        else:
            clean = None
        return clean

    @classmethod
    def get_config_dict(cls, config, param, def_val):
        """Get clean settings correspond to corpus in `opts`."""
        clean_dict = {}
        # normalize dict src/tgt for each dataset
        if hasattr(config, "data"):
            for c_name, corpus in config.data.items():
                clean = cls._get_param(corpus, param, def_val)
                if clean is not None:
                    logger.debug(f"Get {config} for {c_name}: {clean}")
                    clean_dict[c_name] = clean

        return clean_dict

    def warm_up(self, vocabs=None):
        super().warm_up(None)
        try:
            import fasttext
        except ImportError as error:
            raise ImportError(
                "Language identification in the clean transform requires fasttext. "
                'Install it with: python -m pip install "eole[transforms]"'
            ) from error

        self.src_eq_tgt_dict = self.get_config_dict(self.full_config, "src_eq_tgt", True)
        self.same_char_dict = self.get_config_dict(self.full_config, "same_char", True)
        self.same_word_dict = self.get_config_dict(self.full_config, "same_word", True)
        self.scripts_ok_dict = self.get_config_dict(self.full_config, "scripts_ok", ["Latin", "Common"])
        self.scripts_nok_dict = self.get_config_dict(self.full_config, "scripts_nok", [])
        self.src_tgt_ratio_dict = self.get_config_dict(self.full_config, "src_tgt_ratio", 2)
        self.avg_tok_min_dict = self.get_config_dict(self.full_config, "avg_tok_min", 3)
        self.avg_tok_max_dict = self.get_config_dict(self.full_config, "avg_tok_max", 20)
        self.langid_dict = self.get_config_dict(self.full_config, "langid", [])
        fasttext_loc = f"{os.path.dirname(os.path.abspath(__file__))}/lid.176.ftz"

        if not os.path.exists(fasttext_loc):
            urllib.request.urlretrieve(
                "https://dl.fbaipublicfiles.com/" + "fasttext/supervised-models/lid.176.ftz",
                fasttext_loc,
            )
        self.id_func = fasttext.load_model(fasttext_loc)

    def _script_regexes(self, cid):
        """Build the allowed/forbidden script patterns of a corpus, if any."""
        ok_regex = None
        nok_regex = None
        if self.scripts_ok_dict[cid]:
            ok_regex = "[^" + "".join(r"\p{%s}" % sc for sc in self.scripts_ok_dict[cid]) + "]"
        if self.scripts_nok_dict[cid]:
            nok_regex = "[" + "".join(r"\p{%s}" % sc for sc in self.scripts_nok_dict[cid]) + "]"
        return ok_regex, nok_regex

    def _langid(self, text):
        res = self.id_func.predict(text, k=1)
        return res[0][0].replace("__label__", "")

    def _keep_text(self, text, cid, ok_regex, nok_regex):
        """Return True when `text` passes every single-side cleaning rule."""
        if len(text) == 0:
            return False
        if self.same_char_dict[cid] and re.search(r"([^0-9])\1{3}", text):
            # too many same char
            return False
        if self.same_word_dict[cid] and re.search(r"(\ .*|.*\ )\1{2}", text):
            # too many same word
            return False
        avg_tok = len(text) / len(text.split(" "))
        if avg_tok < self.avg_tok_min_dict[cid] or avg_tok > self.avg_tok_max_dict[cid]:
            # average token length out of range
            return False
        if self.scripts_ok_dict[cid] and re.search(ok_regex, text):
            # text does not fully belong to wanted script
            return False
        if self.scripts_nok_dict[cid] and re.search(nok_regex, text):
            # some text belongs to unwanted scripts
            return False
        if self.langid_dict[cid] != [] and self._langid(text) not in self.langid_dict[cid]:
            # langid does not match
            return False
        return True

    def _keep_pair(self, src, tgt, cid):
        """Return True when `src` and `tgt` pass the cross-side cleaning rules."""
        if self.src_eq_tgt_dict[cid] and src == tgt:
            return False
        src_tgt_ratio = (len(src.split(" ")) + 1) / (len(tgt.split(" ")) + 1)
        ratio = self.src_tgt_ratio_dict[cid]
        # Keep the operands and their order: a ratio of 0 must short-circuit
        # before the reciprocal is computed, and NaN must compare as before.
        return not (src_tgt_ratio > ratio or src_tgt_ratio < 1 / ratio)

    def batch_apply(self, batch, is_train=False, stats=None, **kwargs):
        """Convert source and target examples to doc level segments."""
        trf_batch = []
        for ex, _, cid in batch:
            assert isinstance(ex["src"], str), "Clean must be placed before Tokenize"
            ok_regex, nok_regex = self._script_regexes(cid)
            _src = ex["src"]
            if not self._keep_text(_src, cid, ok_regex, nok_regex):
                continue
            if ex["tgt"] is not None:
                _tgt = ex["tgt"]
                if not self._keep_pair(_src, _tgt, cid):
                    continue
                if not self._keep_text(_tgt, cid, ok_regex, nok_regex):
                    continue
            trf_batch.append((ex, self, cid))

        return trf_batch
