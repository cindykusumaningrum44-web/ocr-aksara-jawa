from __future__ import annotations

import json
from pathlib import Path

import torch

from ocr_model import normalize_text

TASK_PREFIXES = {
    "transliterate": "Transliterasi aksara Jawa ke Latin: ",
    "translate": "Terjemahkan bahasa Jawa ke bahasa Indonesia: ",
}


class TranslationModelNotConfigured(RuntimeError):
    pass


class JavaneseTextTranslator:
    """Local ByT5 adapter for transliteration and Indonesian translation."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        device: str | torch.device | None = None,
        model_loader=None,
        tokenizer_loader=None,
    ):
        self.model_dir = Path(model_dir) if model_dir else None
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model_loader = model_loader
        self.tokenizer_loader = tokenizer_loader
        self.model = None
        self.tokenizer = None
        self.test_metrics: dict = {}

    def load_model(self):
        if self.model_dir is None or not self.model_dir.is_dir():
            raise TranslationModelNotConfigured(
                "Atur TRANSLATION_MODEL_DIR ke folder model transliterasi/terjemahan."
            )
        if self.model_loader is None or self.tokenizer_loader is None:
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            except ImportError as error:
                raise RuntimeError(
                    "Paket transformers belum terpasang. Instal dependencies "
                    "project sebelum memuat model translasi."
                ) from error
            model_loader = AutoModelForSeq2SeqLM.from_pretrained
            tokenizer_loader = AutoTokenizer.from_pretrained
        else:
            model_loader = self.model_loader
            tokenizer_loader = self.tokenizer_loader

        self.tokenizer = tokenizer_loader(
            self.model_dir,
            local_files_only=True,
        )
        self.model = model_loader(
            self.model_dir,
            local_files_only=True,
        ).to(self.device)
        self.model.eval()
        metrics_path = self.model_dir / "test_metrics.json"
        if metrics_path.is_file():
            self.test_metrics = json.loads(
                metrics_path.read_text(encoding="utf-8")
            )
        return self.model

    def _generate(self, task: str, text: str) -> str:
        if task not in TASK_PREFIXES:
            raise ValueError(f"Tugas translasi tidak dikenal: {task}")
        if self.model is None:
            self.load_model()
        source = normalize_text(text).strip()
        if not source:
            return ""
        encoded = self.tokenizer(
            TASK_PREFIXES[task] + source,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            generated = self.model.generate(
                **encoded,
                max_new_tokens=192,
                num_beams=4,
            )
        return normalize_text(
            self.tokenizer.decode(
                generated[0],
                skip_special_tokens=True,
            )
        ).strip()

    def transliterate(self, javanese_text: str) -> str:
        return self._generate("transliterate", javanese_text)

    def translate(self, javanese_latin: str) -> str:
        return self._generate("translate", javanese_latin)
