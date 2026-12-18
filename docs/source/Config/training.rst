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
