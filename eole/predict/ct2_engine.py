"""CTranslate2 execution for the optional CT2 backend."""

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from eole.constants import DefaultTokens, InferenceConstants, ModelType
from eole.predict.engine import InferenceEngine
from eole.transforms import TransformPipe, get_transforms_cls, make_transforms
from eole.utils.logging import init_logger
from eole.utils.device import get_device_type
from eole.utils.misc import optional_dependency_error


class InferenceEngineCT2(InferenceEngine):
    """Inference engine subclass to run inference with ctranslate2.

    Args:
        config: inference options
        model_type: Type of model (DECODER or ENCODER_DECODER)
    """

    def __init__(self, config, model_type=None):
        super().__init__(config)

        if model_type is None:
            raise ValueError("A model_type kwarg must be passed for CT2 models.")

        self.model_type = model_type
        self.logger = init_logger(config.log_file)

        self._validate_config()
        self._setup_device()
        self._initialize_transforms()
        self._load_predictor()

    def _validate_config(self):
        """Validate configuration for CT2 inference."""
        if self.config.world_size > 1:
            raise ValueError("CT2 inference does not support world_size > 1")

    def _setup_device(self):
        """Setup device configuration."""
        if len(self.config.gpu_ranks) > 0:
            self.device_id = self.config.gpu_ranks[0]
            self.device_index = self.config.gpu_ranks
            self.device = get_device_type()
        else:
            self.device_id = InferenceConstants.DEFAULT_DEVICE_ID
            self.device_index = 0
            self.device = "cpu"

    def _initialize_transforms(self):
        """Initialize transform classes."""
        self.transforms_cls = get_transforms_cls(self.config._all_transform)

    @property
    def ct2_model_path(self) -> str:
        """Get the ctranslate2 model path."""
        return os.path.join(self.config.get_model_path(), InferenceConstants.CT2_DIR)

    def _load_json(self, filename) -> Dict:
        """Load JSON file from path components."""
        file_path = os.path.join(self.ct2_model_path, filename)
        with open(file_path, "r") as f:
            return json.load(f)

    def _load_config_json(self) -> Dict:
        """Load CT2 config JSON."""
        return self._load_json("config.json")

    def _build_vocab_specials(self, ct2_json: Dict) -> Dict:
        """Build special tokens vocabulary from CT2 config."""
        return {
            "bos_token": ct2_json["bos_token"],
            "eos_token": ct2_json["eos_token"],
            "unk_token": ct2_json["unk_token"],
            "pad_token": ct2_json.get("pad_token", ct2_json["eos_token"]),
        }

    def _load_decoder_vocabs(self, vocabs: Dict):
        """Load vocabularies for decoder-only models."""
        import pyonmttok

        vocab = self._load_json("vocabulary.json")
        src_vocab = pyonmttok.build_vocab_from_tokens(vocab)

        self.config.share_vocab = True
        vocabs["src"] = src_vocab
        vocabs["tgt"] = src_vocab
        vocabs["decoder_start_token"] = ""

    def _load_encoder_decoder_vocabs(self, vocabs: Dict, ct2_json: Dict):
        """Load vocabularies for encoder-decoder models."""
        import pyonmttok

        vocabs["decoder_start_token"] = ct2_json["decoder_start_token"]

        if os.path.exists(os.path.join(self.ct2_model_path, "shared_vocabulary.json")):
            vocab = self._load_json("shared_vocabulary.json")
            src_vocab = pyonmttok.build_vocab_from_tokens(vocab)
            self.config.share_vocab = True
            vocabs["src"] = src_vocab
            vocabs["tgt"] = src_vocab
        else:
            vocab_src = self._load_json("source_vocabulary.json")
            vocab_tgt = self._load_json("target_vocabulary.json")

            src_vocab = pyonmttok.build_vocab_from_tokens(vocab_src)
            tgt_vocab = pyonmttok.build_vocab_from_tokens(vocab_tgt)

            self.config.share_vocab = False
            vocabs["src"] = src_vocab
            vocabs["tgt"] = tgt_vocab

    def _load_vocabs(self) -> Dict:
        """Load all vocabularies for CT2 model."""
        ct2_json = self._load_config_json()

        vocabs = {"specials": self._build_vocab_specials(ct2_json)}

        if self.model_type == ModelType.DECODER:
            self._load_decoder_vocabs(vocabs)
        else:
            self._load_encoder_decoder_vocabs(vocabs, ct2_json)

        return vocabs

    def _build_ct2_predictor(self):
        """Build CT2 generator or translator."""
        try:
            import ctranslate2
        except ImportError as error:
            raise optional_dependency_error("The CTranslate2 backend", "ct2", "ctranslate2") from error

        if self.model_type == ModelType.DECODER:
            return ctranslate2.Generator(
                self.ct2_model_path,
                device=self.device,
                device_index=self.device_index,
            )
        else:
            return ctranslate2.Translator(
                self.ct2_model_path,
                device=self.device,
                device_index=self.device_index,
            )

    def _load_predictor(self):
        """Load CT2 predictor and vocabularies."""
        self.vocabs = self._load_vocabs()
        self.predictor = self._build_ct2_predictor()

        # Build transform pipe
        self.transforms = make_transforms(self.config, self.transforms_cls, self.vocabs)
        self.transforms_pipe = TransformPipe.build_from(self.transforms.values())

    def _prepare_input_tokens(self, batch) -> List[List[str]]:
        """Convert batch source tokens to predictor input format."""
        pad_token = self.vocabs["specials"].get("pad_token", DefaultTokens.PAD)
        pad_token_id = self.vocabs["src"].lookup_token(pad_token)

        input_tokens = []
        for i in range(batch["src"].size(0)):
            start_ids = batch["src"][i, :].cpu().numpy().tolist()
            tokens = [self.vocabs["src"].lookup_index(id) for id in start_ids if id != pad_token_id]
            input_tokens.append(tokens)

        return input_tokens

    def _get_generation_params(self, config) -> Dict[str, Any]:
        """Get common generation parameters for CT2."""
        return {
            "batch_type": "examples" if config.batch_type == "sents" else "tokens",
            "max_batch_size": config.batch_size,
            "beam_size": config.beam_size,
            "num_hypotheses": config.n_best,
            "return_scores": True,
            "sampling_topk": config.top_k,
            "sampling_topp": 1 if config.top_p == 0 else config.top_p,
            "sampling_temperature": config.temperature,
        }

    def _apply_reverse_transform(self, sequence: List[str]) -> str:
        """Apply reverse transform to a single predicted sequence.

        Args:
            sequence: Single sequence of tokens

        Returns:
            Transformed string
        """
        if self.transforms:
            return self.transforms_pipe.apply_reverse(sequence)
        else:
            return " ".join(sequence)

    def _predict_decoder(self, input_tokens: List[List[str]], config) -> Tuple:
        """Run prediction for decoder-only models."""
        params = self._get_generation_params(config)
        params["max_length"] = config.max_length
        params["include_prompt_in_result"] = False

        predicted_batch = self.predictor.generate_batch(start_tokens=input_tokens, **params)

        preds = [[self._apply_reverse_transform(nbest) for nbest in ex.sequences] for ex in predicted_batch]
        scores = [[nbest for nbest in ex.scores] for ex in predicted_batch]

        return scores, None, preds

    def _predict_encoder_decoder(self, input_tokens: List[List[str]], config) -> Tuple:
        """Run prediction for encoder-decoder models."""
        params = self._get_generation_params(config)
        params["max_decoding_length"] = config.max_length

        predicted_batch = self.predictor.translate_batch(input_tokens, **params)

        preds = [[self._apply_reverse_transform(nbest) for nbest in ex.hypotheses] for ex in predicted_batch]
        scores = [[nbest for nbest in ex.scores] for ex in predicted_batch]

        return scores, None, preds

    def predict_batch(self, batch) -> Tuple:
        """Predict a single batch using CT2."""
        input_tokens = self._prepare_input_tokens(batch)

        if self.model_type == ModelType.DECODER:
            return self._predict_decoder(input_tokens, self.config)
        elif self.model_type == ModelType.ENCODER_DECODER:
            return self._predict_encoder_decoder(input_tokens, self.config)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def _predict(
        self, infer_iter, settings: Optional[Dict[str, Any]] = None
    ) -> Tuple[List[List[float]], Optional[List[List[float]]], List[List[str]]]:
        """Run prediction on inference iterator."""
        # TODO: convert settings to CT2 naming
        predictions = {"scores": [], "preds": [], "cid_line_number": []}

        for batch, bucket_idx in infer_iter:
            scores, _, preds = self.predict_batch(batch)
            predictions["scores"].extend(scores)
            predictions["preds"].extend(preds)
            predictions["cid_line_number"].extend(batch["cid_line_number"])

        # Sort by original line number
        sorted_data = sorted(
            zip(
                predictions["cid_line_number"],
                predictions["preds"],
                predictions["scores"],
            )
        )

        sorted_predictions = {
            "cid_line_number": [item[0] for item in sorted_data],
            "preds": [item[1] for item in sorted_data],
            "scores": [item[2] for item in sorted_data],
        }

        return sorted_predictions["scores"], None, sorted_predictions["preds"]

    def _score(self, infer_iter, settings: Optional[Dict[str, Any]] = None):
        """Scoring is not implemented for CT2."""
        raise NotImplementedError("The scoring with InferenceEngineCT2 is not implemented.")
