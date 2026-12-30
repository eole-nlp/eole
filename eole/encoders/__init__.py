"""Module defining encoders."""

from eole.encoders.transformer import TransformerEncoder
from eole.encoders.rnn_encoder import RNNEncoder
from eole.encoders.cnn_encoder import CNNEncoder
from eole.encoders.mean_encoder import MeanEncoder
from eole.encoders.vision import VisionEncoder
from eole.encoders.audio import AudioEncoder
from eole.encoders.conformer import ConformerEncoder
from eole.encoders.wav2vec2 import Wav2Vec2Encoder

str2enc = {
    "rnn": RNNEncoder,
    "brnn": RNNEncoder,
    "cnn": CNNEncoder,
    "transformer": TransformerEncoder,
    "mean": MeanEncoder,
    "vision": VisionEncoder,
    "audio": AudioEncoder,
    "conformer": ConformerEncoder,
    "wav2vec2": Wav2Vec2Encoder,
}
