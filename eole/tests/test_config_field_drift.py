"""Guards against the same option being declared twice with diverging definitions.

Config fields are inherited, so a subclass that re-declares a field silently replaces
whatever it inherited: the value a user ends up with then depends on the class they
happen to instantiate, not on the documentation. Specialising a field is occasionally
intended (a model config pins its own ``architecture``), but it has to be a decision
we can see, not an accident.
"""

import typing
import unittest

import eole.config.common
import eole.config.data
import eole.config.inference
import eole.config.models
import eole.config.recipes
import eole.config.run
import eole.config.training
from eole.config.config import Config
from eole.config.data import CorpusReadingConfig
from eole.config.run import BuildVocabConfig, PredictConfig, TrainConfig

# Importing these modules registers every Config subclass that the checks below walk.
CONFIG_MODULES = (
    eole.config.common,
    eole.config.data,
    eole.config.inference,
    eole.config.models,
    eole.config.recipes,
    eole.config.run,
    eole.config.training,
)

# Re-declarations that deliberately give a field a different default than the class they
# inherit from. Each entry is a decision, so keep the list short and the reason next to it.
ALLOWED_DEFAULT_OVERRIDES = {
    ("AudioEncoderConfig", "position_encoding_type"): "an audio encoder uses learned positions, not RoPE",
    ("BuildVocabConfig", "n_sample"): "only a sample of each corpus is needed to build a vocabulary",
    ("PredictConfig", "model_path"): "decoding needs at least one model path, and accepts an ensemble list",
    ("TransformerEncoderScorerModelConfig", "encoder"): "an encoder scorer model always has an encoder",
}

# Options every config that iterates over corpora must expose with the same type, default
# and help text. The config trees are separate, so this is what keeps them in sync.
SHARED_OPTIONS = {
    "skip_empty_level": (TrainConfig, BuildVocabConfig, PredictConfig),
    "share_vocab": (TrainConfig, BuildVocabConfig, PredictConfig),
}


def config_classes():
    """Every Config subclass currently registered, keyed by name."""
    found, pending = {}, [Config]
    while pending:
        for subclass in pending.pop().__subclasses__():
            found.setdefault(subclass.__name__, subclass)
            pending.append(subclass)
    return found


def declared_here(cls):
    """Names the class declares itself, as opposed to the ones it inherits."""
    return [name for name in cls.__annotations__ if name in cls.model_fields]


def inherited_from(cls, name):
    """The closest base class of ``cls`` that declares ``name``, if any."""
    for base in cls.__mro__[1:]:
        if issubclass(base, Config) and name in getattr(base, "__annotations__", {}) and name in base.model_fields:
            return base
    return None


def default_signature(field):
    """Comparable description of what a field defaults to."""
    if field.default_factory is not None:
        return f"factory:{getattr(field.default_factory, '__name__', field.default_factory)}"
    if field.is_required():
        return "required"
    return repr(field.default)


def pins_a_variant(field):
    """Whether the field narrows to a ``Literal``, i.e. the class says which variant it is."""
    return typing.get_origin(field.annotation) is typing.Literal


class TestConfigFieldDrift(unittest.TestCase):
    def test_subclass_does_not_change_an_inherited_default(self):
        unexpected = []
        for class_name, cls in config_classes().items():
            for name in declared_here(cls):
                base = inherited_from(cls, name)
                if base is None:
                    continue
                if default_signature(base.model_fields[name]) == default_signature(cls.model_fields[name]):
                    continue
                if pins_a_variant(cls.model_fields[name]):
                    continue
                if (class_name, name) in ALLOWED_DEFAULT_OVERRIDES:
                    continue
                unexpected.append(
                    f"{class_name}.{name} overrides {base.__name__} "
                    f"({default_signature(base.model_fields[name])} -> {default_signature(cls.model_fields[name])})"
                )
        self.assertEqual(
            unexpected,
            [],
            "a re-declared field must keep the inherited default, "
            "or be registered in ALLOWED_DEFAULT_OVERRIDES with a reason",
        )

    def test_subclass_does_not_redeclare_a_field_verbatim(self):
        redundant = []
        for class_name, cls in config_classes().items():
            for name in declared_here(cls):
                base = inherited_from(cls, name)
                if base is None:
                    continue
                base_field, field = base.model_fields[name], cls.model_fields[name]
                if str(base_field.annotation) == str(field.annotation) and default_signature(
                    base_field
                ) == default_signature(field):
                    redundant.append(f"{class_name}.{name} duplicates {base.__name__}.{name}")
        self.assertEqual(
            redundant,
            [],
            "the field is already inherited: delete the re-declaration instead of copying it",
        )

    def test_shared_options_are_defined_the_same_way_everywhere(self):
        for name, classes in SHARED_OPTIONS.items():
            definitions = {
                (
                    str(cls.model_fields[name].annotation),
                    default_signature(cls.model_fields[name]),
                    cls.model_fields[name].description,
                )
                for cls in classes
            }
            self.assertEqual(
                len(definitions),
                1,
                f"'{name}' is exposed by {[cls.__name__ for cls in classes]} but declared differently: {definitions}",
            )

    def test_corpus_reading_option_is_declared_once(self):
        owners = [name for name, cls in config_classes().items() if "skip_empty_level" in declared_here(cls)]
        self.assertEqual(owners, [CorpusReadingConfig.__name__])
        for cls in (TrainConfig, BuildVocabConfig, PredictConfig):
            self.assertIn(CorpusReadingConfig, cls.__mro__)


if __name__ == "__main__":
    unittest.main()
