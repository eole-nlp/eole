Framework
=================

Model
-----

.. autoclass:: eole.models.model.BaseModel
    :members:
    
.. autoclass:: eole.models.model.EncoderDecoderModel
    :members:

.. autoclass:: eole.models.model.DecoderModel
    :members:

.. autoclass:: eole.models.model.EncoderModel
    :members:

.. autoclass:: eole.models.model.VisionEncoderDecoderModel
    :members:

.. autoclass:: eole.models.model.AudioEncoderDecoderModel
    :members:

Native scorers
--------------

.. autoclass:: eole.models.model.EncoderDecoderScoringModel

.. autoclass:: eole.models.model.EncoderScoringModel

Trainer
-------

.. autoclass:: eole.api.TrainingPipeline
    :members:

.. autoclass:: eole.api.TrainingProgress

.. autoclass:: eole.api.TrainingResult

.. autofunction:: eole.training.train

.. autoclass:: eole.training.trainer.Trainer
    :members:

.. autoclass:: eole.utils.Statistics
    :members:

Loss
----

.. autoclass:: eole.training.loss.LossCompute
    :members:

Optimizer
---------

.. autoclass:: eole.training.optimizers.Optimizer
    :members:


Inference Engine
----------------

.. autoclass:: eole.inference_engine.InferenceEngine
    :members:

.. autoclass:: eole.inference_engine.InferenceEnginePY
    :members:

.. autoclass:: eole.inference_engine.InferenceEngineCT2
    :members:
