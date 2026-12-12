from __future__ import annotations

import io
import json
import unicodedata
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
from PIL import Image

PARSEQ_REPO = "baudm/parseq:1902db043c029a7e03a3818c616c06600af574be"
IMAGE_HEIGHT = 64
IMAGE_WIDTH = 512
BLANK_INDEX = 0


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", str(text)).replace("\u200b", "")


def read_model_bundle(
    checkpoint_path: str | Path,
    vocab_path: str | Path | None = None,
) -> tuple[dict, dict[str, int]]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {path}")

    checkpoint_bytes = None
    vocabulary = None
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            checkpoints = [
                name for name in names
                if Path(name).name == "best_aksara_jawa_v3.3.1.pth"
            ]
            vocabularies = [
                name for name in names
                if Path(name).name == "vocab_v3.3.1.json"
            ]
            if len(checkpoints) != 1 or len(vocabularies) != 1:
                raise ValueError(
                    "Arsip harus berisi tepat satu best_aksara_jawa_v3.3.1.pth "
                    "dan satu vocab_v3.3.1.json."
                )
            checkpoint_bytes = archive.read(checkpoints[0])
            vocabulary = json.loads(archive.read(vocabularies[0]).decode("utf-8-sig"))

    if checkpoint_bytes is None:
        checkpoint_bytes = path.read_bytes()

    try:
        checkpoint = torch.load(
            io.BytesIO(checkpoint_bytes),
            map_location="cpu",
            weights_only=True,
        )
    except Exception as error:
        raise ValueError(
            f"Checkpoint tidak dapat dibaca dengan loader weights-only: {path}"
        ) from error

    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("model_state"), dict
    ):
        raise ValueError("Format checkpoint tidak memiliki dictionary model_state.")

    if vocabulary is None:
        if "vocab" in checkpoint:
            vocabulary = checkpoint["vocab"]
        else:
            candidates = []
            if vocab_path is not None:
                candidates.append(Path(vocab_path))
            candidates.extend([
                path.with_name("vocab.json"),
                path.with_name("vocab_v3.3.1.json"),
            ])
            selected = next((candidate for candidate in candidates if candidate.is_file()), None)
            if selected is None:
                raise FileNotFoundError(
                    "Vocabulary tidak ditemukan. Berikan vocab_path atau gunakan "
                    "arsip V3.3.1 yang memuat vocab_v3.3.1.json."
                )
            vocabulary = json.loads(selected.read_text(encoding="utf-8-sig"))

    if not isinstance(vocabulary, dict):
        raise ValueError("Vocabulary harus berupa mapping karakter ke indeks.")
    try:
        vocabulary = {str(char): int(index) for char, index in vocabulary.items()}
    except (TypeError, ValueError) as error:
        raise ValueError("Isi vocabulary tidak valid.") from error
    expected_indices = set(range(1, len(vocabulary) + 1))
    if set(vocabulary.values()) != expected_indices:
        raise ValueError("Indeks vocabulary harus unik dan berurutan mulai dari 1.")

    return checkpoint, vocabulary


class AksaraCRNN(nn.Module):
    def __init__(self, crnn: nn.Module):
        super().__init__()
        self.crnn = crnn

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.crnn.model.cnn(images)
        features = F.adaptive_avg_pool2d(features, (1, None))
        features = features.squeeze(2).permute(0, 2, 1)
        logits = self.crnn.model.rnn(features)
        return F.log_softmax(logits, dim=2)


def build_crnn(
    num_classes: int,
    model_factory: Callable[[], nn.Module] | None = None,
) -> AksaraCRNN:
    if model_factory is None:
        try:
            crnn = torch.hub.load(
                PARSEQ_REPO,
                "crnn",
                pretrained=False,
                trust_repo=True,
            )
        except Exception as error:
            raise RuntimeError(
                "Gagal memuat arsitektur CRNN PARSeq. Pastikan koneksi internet "
                "tersedia saat pertama kali dan seluruh dependencies dari "
                "requirements.txt sudah terpasang."
            ) from error
    else:
        crnn = model_factory()

    try:
        output_layer = crnn.model.rnn[1].linear
    except (AttributeError, IndexError, TypeError) as error:
        raise TypeError(
            "Factory CRNN harus menyediakan model.rnn[1].linear seperti "
            "arsitektur baudm/parseq CRNN."
        ) from error

    crnn.model.rnn[1].linear = nn.Linear(
        output_layer.in_features,
        num_classes,
        bias=output_layer.bias is not None,
    )
    return AksaraCRNN(crnn)


def load_state_with_vocabulary_transfer(
    model: AksaraCRNN,
    checkpoint: dict,
    source_vocab: dict[str, int],
    target_vocab: dict[str, int],
) -> None:
    source_state = checkpoint["model_state"]
    target_state = model.state_dict()
    output_weight_key = "crnn.model.rnn.1.linear.weight"
    output_bias_key = "crnn.model.rnn.1.linear.bias"
    if output_weight_key not in source_state or output_weight_key not in target_state:
        raise ValueError("Checkpoint tidak memiliki output head CRNN yang dikenali.")

    source_weight = source_state[output_weight_key]
    target_weight = target_state[output_weight_key]
    if source_weight.shape[0] != len(source_vocab) + 1:
        raise ValueError("Ukuran output checkpoint tidak cocok dengan vocabulary sumber.")
    if target_weight.shape[0] != len(target_vocab) + 1:
        raise ValueError("Ukuran output model tidak cocok dengan vocabulary target.")
    if source_weight.shape[1:] != target_weight.shape[1:]:
        raise ValueError("Dimensi feature output checkpoint tidak cocok.")

    transferable = {
        key: value
        for key, value in source_state.items()
        if key in target_state
        and key not in {output_weight_key, output_bias_key}
        and target_state[key].shape == value.shape
    }
    incompatible = set(source_state) - set(transferable) - {
        output_weight_key,
        output_bias_key,
    }
    if incompatible:
        raise ValueError(
            "Checkpoint memiliki parameter yang tidak dikenal: "
            + ", ".join(sorted(incompatible))
        )
    missing, unexpected = model.load_state_dict(transferable, strict=False)
    allowed_missing = {output_weight_key, output_bias_key}
    if unexpected or set(missing) != allowed_missing:
        raise ValueError(
            f"Checkpoint tidak cocok dengan model. Missing={missing}; "
            f"unexpected={unexpected}"
        )

    with torch.no_grad():
        target_state[output_weight_key][BLANK_INDEX].copy_(
            source_weight[BLANK_INDEX]
        )
        if output_bias_key in source_state:
            target_state[output_bias_key][BLANK_INDEX].copy_(
                source_state[output_bias_key][BLANK_INDEX]
            )
        for char, target_index in target_vocab.items():
            source_index = source_vocab.get(char)
            if source_index is None:
                continue
            target_state[output_weight_key][target_index].copy_(
                source_weight[source_index]
            )
            if output_bias_key in source_state:
                target_state[output_bias_key][target_index].copy_(
                    source_state[output_bias_key][source_index]
                )
    model.load_state_dict(target_state, strict=True)


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    if not isinstance(image, Image.Image):
        raise TypeError("Image input harus berupa PIL.Image.")
    grayscale = np.asarray(image.convert("L"))
    scale = min(
        IMAGE_HEIGHT / grayscale.shape[0],
        IMAGE_WIDTH / grayscale.shape[1],
    )
    resized_size = (
        max(1, min(IMAGE_WIDTH, round(grayscale.shape[1] * scale))),
        max(1, min(IMAGE_HEIGHT, round(grayscale.shape[0] * scale))),
    )
    resized = cv2.resize(
        grayscale,
        resized_size,
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((IMAGE_HEIGHT, IMAGE_WIDTH), 255, dtype=np.uint8)
    y_offset = (IMAGE_HEIGHT - resized.shape[0]) // 2
    canvas[y_offset:y_offset + resized.shape[0], :resized.shape[1]] = resized
    array = canvas.astype(np.float32) / 255.0
    array = (array - 0.5) / 0.5
    tensor = torch.from_numpy(array).unsqueeze(0).repeat(3, 1, 1)
    return tensor


def ctc_greedy_decode(
    log_probabilities: torch.Tensor,
    idx_to_char: dict[int, str],
    blank_index: int = BLANK_INDEX,
) -> tuple[str, float]:
    if log_probabilities.ndim != 2:
        raise ValueError("log_probabilities harus berbentuk [time, classes].")
    probabilities = log_probabilities.exp()
    indices = log_probabilities.argmax(dim=1).tolist()
    scores = probabilities.max(dim=1).values.tolist()
    decoded: list[str] = []
    emitted_scores: list[float] = []
    previous = None
    for index, score in zip(indices, scores):
        if index != previous and index != blank_index:
            char = idx_to_char.get(index)
            if char is not None:
                decoded.append(char)
                emitted_scores.append(float(score))
        previous = index
    text = normalize_text("".join(decoded))
    mean_score = sum(emitted_scores) / len(emitted_scores) if emitted_scores else 0.0
    return text, mean_score
