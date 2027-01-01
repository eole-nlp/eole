"""Model settings that must remain visible to the 0.7.5 recovery check."""

import pytest

from eole.training.recovery import _model_settings_075


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("encoder", "attention_softcap", 50.0),
        ("decoder", "attention_softcap", 50.0),
        ("encoder", "layer_types", ["full_attention"]),
        ("decoder", "layer_types", None),  # Already present in 0.7.5.
        ("encoder", "centered_window", True),
        ("decoder", "cross_attention_hidden_size", 32),
        ("decoder", "final_logit_softcap", 30.0),
        ("decoder", "merged_attention", True),
    ],
)
def test_legacy_signature_retains_behavior_changes(section, key, value):
    assert _model_settings_075({section: {key: value}}) == {section: {key: value}}
