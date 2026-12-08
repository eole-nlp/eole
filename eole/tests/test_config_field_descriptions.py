"""Every config field carries a description.

The description is what a user reads: it is the ``--help`` text of the flag the field
generates, and the sentence under the field in the generated config reference. A field
without one is invisible, which is how much of `eole/config` looked before this check.
"""

import eole.config.common
import eole.config.data
import eole.config.inference
import eole.config.models
import eole.config.recipes
import eole.config.run
import eole.config.training
from eole.config.config import Config

# Importing these modules registers every Config subclass the walk below visits.
CONFIG_MODULES = (
    eole.config.common,
    eole.config.data,
    eole.config.inference,
    eole.config.models,
    eole.config.recipes,
    eole.config.run,
    eole.config.training,
)


def config_classes():
    """Every Config subclass declared in the config package, keyed by name.

    Configs a test defines locally are skipped: they exist to exercise the bridge or a
    validator, and are not part of what a user reads.
    """
    found, pending = {}, [Config]
    while pending:
        for subclass in pending.pop().__subclasses__():
            if subclass.__module__.startswith("eole.config"):
                found.setdefault(subclass.__name__, subclass)
            pending.append(subclass)
    return found


def test_every_config_field_has_a_description():
    undocumented = [
        f"{class_name}.{name}"
        for class_name, cls in sorted(config_classes().items())
        for name, field in cls.model_fields.items()
        # A leading underscore marks an internal field: not a flag, not documented.
        if not name.startswith("_") and not (field.description or "").strip()
    ]

    assert undocumented == [], (
        "every config field needs a description, since it is the --help text of its flag "
        f"and the field's line in the config reference: {undocumented}"
    )
