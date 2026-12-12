from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from ocr_model import (
    build_crnn,
    ctc_greedy_decode,
    image_to_tensor,
    load_state_with_vocabulary_transfer,
    read_model_bundle,
)


class RecognitionModelNotConfigured(RuntimeError):
    pass


class AksaraRecognizer:
    """CRNN/PARSeq adapter for the teammate V3.3.1 checkpoint and fine-tuned models."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        vocab_path: str | Path | None = None,
        device: str | torch.device | None = None,
        model_factory=None,
    ):
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.vocab_path = Path(vocab_path) if vocab_path else None
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model_factory = model_factory
        self.model = None
        self.idx_to_char: dict[int, str] = {}

    def load_model(self):
        if self.checkpoint is None:
            raise RecognitionModelNotConfigured(
                "Atur RECOGNIZER_CHECKPOINT ke arsip ZIP atau checkpoint CRNN."
            )
        checkpoint, vocabulary = read_model_bundle(
            self.checkpoint,
            self.vocab_path,
        )
        model = build_crnn(
            len(vocabulary) + 1,
            model_factory=self.model_factory,
        )
        load_state_with_vocabulary_transfer(
            model,
            checkpoint,
            vocabulary,
            vocabulary,
        )
        model.to(self.device)
        model.eval()
        self.idx_to_char = {index: char for char, index in vocabulary.items()}
        self.model = model
        return model

    def predict_line_with_score(self, image: Image.Image) -> tuple[str, float]:
        if self.model is None:
            self.load_model()
        if not isinstance(image, Image.Image):
            raise TypeError("predict_line menerima gambar PIL.Image.")
        tensor = image_to_tensor(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            log_probabilities = self.model(tensor)[0]
        return ctc_greedy_decode(log_probabilities, self.idx_to_char)

    def predict_line(self, image: Image.Image) -> str:
        text, _ = self.predict_line_with_score(image)
        return text
