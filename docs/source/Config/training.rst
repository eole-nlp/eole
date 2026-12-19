Training
=================

.. autopydantic_model:: eole.config.training.OptimizerConfig
.. autopydantic_model:: eole.config.training.TrainingConfig

Corpus weights after filtering
------------------------------

By default, corpus weights determine how many examples are drawn before
transforms and score filtering. To target the ratio of surviving examples,
enable the following training option.

.. code-block:: yaml

    training:
      adjust_corpus_weights: true

For example, with equal weights, if one corpus retains every example and
another retains one in four, the iterator aims to draw four times as many
examples from the second corpus. Each worker estimates retention after
each bucket, giving the latest observation 20% weight after initialization.

The ratio is approximate. Compensation is capped at 20 times the configured
weight. A corpus with no survivors over a full pass is sampled at its original
weight so it can recover. Counts are measured before minibatch deduplication
and reflect examples, regardless of their token lengths.

Checkpoint publication
----------------------

Training writes a complete checkpoint in a temporary directory on the
same filesystem before renaming it to ``step_N``. On systems with symlinks,
the root files point through a shared ``latest`` directory link. One atomic
link replacement publishes the new step. If another process is training,
use a specific retained ``step_N`` directory to read several files from
the same step. An existing step directory is never overwritten. Choose
a fresh output directory when restarting a run from an earlier step.

On systems without symlink privileges, Eole stages copies and rolls back
ordinary publication errors. A process or machine crash during the copy
fallback can still leave mixed root files. Resume from a complete
``step_N`` directory in that case.
