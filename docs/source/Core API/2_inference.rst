Prediction
==================

Predictions
-------------

.. autoclass:: eole.predict.prediction.Prediction
    :members:

.. autoclass:: eole.predict.prediction.PredictionBuilder
    :members:

Predictor Classes
-----------------

.. autoclass:: eole.predict.inference.Inference
    :members:

.. autoclass:: eole.predict.Translator
    :members:

.. autoclass:: eole.predict.GeneratorLM
    :members:

.. autoclass:: eole.predict.EncoderPredictor
    :members:

.. autoclass:: eole.predict.AudioPredictor
    :members:

Streaming
---------

.. autoclass:: eole.predict.streamer.GenerationStreamer
    :members:

Decoding Strategies
--------------------
.. autoclass:: eole.predict.decode_strategy.DecodeStrategy
    :members:

.. autoclass:: eole.predict.beam_search.BeamSearchBase
    :members:

.. autoclass:: eole.predict.beam_search.BeamSearch
    :members:

.. autofunction:: eole.predict.greedy_search.sample_with_temperature

.. autoclass:: eole.predict.greedy_search.GreedySearch
    :members:

Scoring
--------
.. autoclass:: eole.predict.penalties.PenaltyBuilder
    :members:

.. autoclass:: eole.predict.GNMTGlobalScorer
    :members:

Server application
------------------

.. autofunction:: eole.server.app.create_app
