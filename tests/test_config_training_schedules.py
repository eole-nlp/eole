"""Empty schedule lists in the training config mean "leave the default alone".

The trainer reads every schedule with ``values[0]``, so it cannot take an empty
list: a config file that writes ``dropout: []`` has to keep behaving like an unset
option instead of raising ``IndexError`` when training starts.
"""

from eole.config.training import TrainingConfig
from eole.training.trainer import ScheduledParameter

SCHEDULES = {
    "accum_count": [1],
    "accum_steps": [0],
    "dropout": [0.3],
    "attention_dropout": [0.1],
    "dropout_steps": [0],
    "estim_loss_lambda": [1.0],
    "estim_loss_lambda_steps": [0],
}


def test_empty_schedule_lists_fall_back_to_their_default():
    cfg = TrainingConfig(**{name: [] for name in SCHEDULES})

    for name, expected in SCHEDULES.items():
        assert getattr(cfg, name) == expected, name


def test_a_null_schedule_falls_back_to_its_default():
    cfg = TrainingConfig(**{name: None for name in SCHEDULES})

    for name, expected in SCHEDULES.items():
        assert getattr(cfg, name) == expected, name


def test_a_set_schedule_is_kept_as_written():
    cfg = TrainingConfig(dropout=[0.1, 0.2], attention_dropout=[0.0, 0.0], dropout_steps=[0, 100])

    assert cfg.dropout == [0.1, 0.2]
    assert cfg.dropout_steps == [0, 100]


def test_the_trainer_can_schedule_from_a_config_with_empty_lists():
    cfg = TrainingConfig(dropout=[], dropout_steps=[])
    scheduled = ScheduledParameter(cfg.dropout, cfg.dropout_steps, "dropout/attention_dropout")

    assert scheduled.current_value == 0.3
    assert scheduled.update(5) is False


def test_the_default_schedule_is_not_shared_between_configs():
    first = TrainingConfig(dropout=[])
    first.dropout.append(0.9)

    assert TrainingConfig(dropout=[]).dropout == [0.3]
