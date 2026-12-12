from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ocr_model import (  # noqa: E402
    build_crnn,
    ctc_greedy_decode,
    image_to_tensor,
    load_state_with_vocabulary_transfer,
    normalize_text,
    read_model_bundle,
)
from training_data import (  # noqa: E402
    assert_group_disjoint,
    grouped_split,
    load_paired_rows,
)


class OCRDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        indices: list[int],
        vocabulary: dict[str, int],
        augment: bool = False,
        seed: int = 2026,
    ):
        self.rows = rows
        self.indices = indices
        self.vocabulary = vocabulary
        self.augment = augment
        self.seed = seed

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        row = self.rows[index]
        with Image.open(row["image_path"]) as source:
            image = source.convert("RGB")
        if self.augment:
            rng = random.Random(self.seed + index + int(time.time() // 60))
            if rng.random() < 0.35:
                image = image.rotate(
                    rng.uniform(-1.5, 1.5),
                    resample=Image.Resampling.BICUBIC,
                    fillcolor=(255, 255, 255),
                )
            if rng.random() < 0.5:
                image = ImageEnhance.Contrast(image).enhance(
                    rng.uniform(0.85, 1.2)
                )
            if rng.random() < 0.5:
                image = ImageEnhance.Brightness(image).enhance(
                    rng.uniform(0.9, 1.1)
                )

        text = normalize_text(str(row["text"]))
        try:
            target = torch.tensor(
                [self.vocabulary[char] for char in text],
                dtype=torch.long,
            )
        except KeyError as error:
            raise ValueError(
                f"Karakter {error.args[0]!r} tidak ada di vocabulary."
            ) from error
        return image_to_tensor(image), target, len(target)


def collate_ocr_batch(batch):
    images, targets, target_lengths = zip(*batch)
    return (
        torch.stack(images),
        torch.cat(targets),
        torch.tensor(target_lengths, dtype=torch.long),
    )


def sequence_edit_distance(left: list[str], right: list[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row_index, left_char in enumerate(left, start=1):
        current = [row_index]
        for column_index, right_char in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[column_index] + 1,
                previous[column_index - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def edit_distance(left: str, right: str) -> int:
    return sequence_edit_distance(list(left), list(right))


def score_texts(predictions: list[str], references: list[str]) -> dict[str, float]:
    char_errors = 0
    char_count = 0
    word_errors = 0
    word_count = 0
    exact = 0
    for prediction, reference in zip(predictions, references):
        prediction = normalize_text(prediction)
        reference = normalize_text(reference)
        char_errors += edit_distance(prediction, reference)
        char_count += max(1, len(reference))
        predicted_words = prediction.split()
        reference_words = reference.split()
        word_errors += sequence_edit_distance(predicted_words, reference_words)
        word_count += max(1, len(reference_words))
        exact += prediction == reference
    count = max(1, len(references))
    return {
        "cer": char_errors / max(1, char_count),
        "wer": word_errors / max(1, word_count),
        "exact_match": exact / count,
        "samples": float(len(references)),
    }


def evaluate(model, loader, vocabulary, device):
    idx_to_char = {index: char for char, index in vocabulary.items()}
    predictions: list[str] = []
    references: list[str] = []
    model.eval()
    with torch.inference_mode():
        for images, targets, target_lengths in loader:
            images = images.to(device)
            outputs = model(images)
            for output in outputs:
                prediction, _ = ctc_greedy_decode(output, idx_to_char)
                predictions.append(prediction)
            offset = 0
            for length in target_lengths.tolist():
                values = targets[offset:offset + length].tolist()
                references.append("".join(idx_to_char[index] for index in values))
                offset += length
    return score_texts(predictions, references)


def save_checkpoint(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune a PARSeq CRNN on paired Javanese line images and text."
    )
    parser.add_argument(
        "--metadata",
        action="append",
        required=True,
        help="Metadata CSV; repeat for additional real/manual datasets.",
    )
    parser.add_argument(
        "--target",
        choices=["transcription", "transliteration"],
        default="transcription",
    )
    parser.add_argument(
        "--init-checkpoint",
        help="V3.3.1 ZIP/PTH or a prior trained checkpoint for transfer learning.",
    )
    parser.add_argument("--init-vocab", help="Vocabulary JSON for standalone PTH files.")
    parser.add_argument("--resume", help="Resume from a saved last.pt checkpoint.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "runs" / "recognizer",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--languages",
        default="jawa,jav",
        help="Comma-separated accepted lang labels, or 'all'.",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch-size, dan learning-rate harus positif.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    language_values = {
        value.strip().casefold()
        for value in args.languages.split(",")
        if value.strip()
    }
    languages = None if "all" in language_values else language_values
    rows = load_paired_rows(args.metadata, args.target, languages)

    resume_checkpoint = None
    resume_vocab = None
    if args.resume:
        resume_checkpoint, resume_vocab = read_model_bundle(args.resume)
        if resume_checkpoint.get("target") != args.target:
            raise ValueError(
                f"Checkpoint resume target={resume_checkpoint.get('target')!r}, "
                f"sedangkan target yang dipilih {args.target!r}."
            )
        vocabulary = resume_vocab
    else:
        vocabulary = {
            char: index
            for index, char in enumerate(
                sorted({char for row in rows for char in str(row["text"])}),
                start=1,
            )
        }

    for row in rows:
        unknown = set(str(row["text"])) - set(vocabulary)
        if unknown:
            raise ValueError(
                f"Data baru memuat karakter di luar vocabulary: {sorted(unknown)!r}. "
                "Buat vocabulary baru dan mulai fine-tuning dari checkpoint awal."
            )

    split = grouped_split(rows, seed=args.seed)
    assert_group_disjoint(rows, split)
    split_group_ids = {
        name: sorted({str(rows[index]["group"]) for index in indices})
        for name, indices in split.items()
    }
    if (
        set(split_group_ids["train"]) & set(split_group_ids["val"])
        or set(split_group_ids["train"]) & set(split_group_ids["test"])
        or set(split_group_ids["val"]) & set(split_group_ids["test"])
    ):
        raise AssertionError("Grup sumber bocor melintasi split.")

    loaders = {}
    for name in ("train", "val", "test"):
        dataset = OCRDataset(
            rows,
            split[name],
            vocabulary,
            augment=name == "train",
            seed=args.seed,
        )
        loaders[name] = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=name == "train",
            num_workers=args.workers,
            collate_fn=collate_ocr_batch,
            pin_memory=torch.cuda.is_available(),
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_crnn(len(vocabulary) + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    start_epoch = 0
    best_cer = float("inf")
    stale_epochs = 0

    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state"], strict=True)
        optimizer_state = resume_checkpoint.get("optimizer_state")
        if optimizer_state:
            optimizer.load_state_dict(optimizer_state)
        start_epoch = int(resume_checkpoint["epoch"])
        best_cer = float(resume_checkpoint.get("best_val_cer", float("inf")))
        stale_epochs = int(resume_checkpoint.get("stale_epochs", 0))
    elif args.init_checkpoint:
        initial_checkpoint, initial_vocab = read_model_bundle(
            args.init_checkpoint,
            args.init_vocab,
        )
        load_state_with_vocabulary_transfer(
            model,
            initial_checkpoint,
            initial_vocab,
            vocabulary,
        )

    model.to(device)
    output_dir = args.output_dir.resolve() / args.target
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "grouping": "document_id/source_group/transcription",
                "counts": {name: len(indices) for name, indices in split.items()},
                "groups": split_group_ids,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    history = []
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        steps = 0
        for images, targets, target_lengths in loaders["train"]:
            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)
            optimizer.zero_grad(set_to_none=True)
            log_probabilities = model(images)
            batch_size, time_steps, _ = log_probabilities.shape
            input_lengths = torch.full(
                (batch_size,),
                time_steps,
                dtype=torch.long,
                device=device,
            )
            loss = criterion(
                log_probabilities.transpose(0, 1),
                targets,
                input_lengths,
                target_lengths,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"CTC loss tidak finite pada epoch {epoch + 1}, step {steps + 1}."
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += float(loss.detach())
            steps += 1

        validation = evaluate(model, loaders["val"], vocabulary, device)
        average_loss = epoch_loss / max(1, steps)
        history.append({
            "epoch": epoch + 1,
            "train_loss": average_loss,
            **{f"val_{key}": value for key, value in validation.items()},
        })
        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"loss={average_loss:.4f} "
            f"val_CER={validation['cer']:.4f} "
            f"val_WER={validation['wer']:.4f} "
            f"val_exact={validation['exact_match']:.3f}",
            flush=True,
        )

        if validation["cer"] < best_cer:
            best_cer = validation["cer"]
            stale_epochs = 0
            save_checkpoint(output_dir / "best.pt", {
                "model_state": model.state_dict(),
                "vocab": vocabulary,
                "target": args.target,
                "epoch": epoch + 1,
                "best_val_cer": best_cer,
                "val_metrics": validation,
                "image_height": 64,
                "image_width": 512,
                "architecture": "baudm/parseq CRNN CTC",
            })
        else:
            stale_epochs += 1

        save_checkpoint(output_dir / "last.pt", {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "vocab": vocabulary,
            "target": args.target,
            "epoch": epoch + 1,
            "best_val_cer": best_cer,
            "stale_epochs": stale_epochs,
            "image_height": 64,
            "image_width": 512,
            "architecture": "baudm/parseq CRNN CTC",
        })
        (output_dir / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if stale_epochs >= args.patience:
            print(f"Early stopping setelah {args.patience} epoch tanpa perbaikan.")
            break

    best_checkpoint, best_vocabulary = read_model_bundle(output_dir / "best.pt")
    best_model = build_crnn(len(best_vocabulary) + 1)
    best_model.load_state_dict(best_checkpoint["model_state"], strict=True)
    best_model.to(device)
    test_metrics = evaluate(best_model, loaders["test"], vocabulary, device)
    (output_dir / "test_metrics.json").write_text(
        json.dumps(
            {
                "target": args.target,
                "test": test_metrics,
                "note": "Test split is held out by source group; inspect real-camera examples separately.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Best checkpoint:", output_dir / "best.pt")
    print("Held-out test metrics:", json.dumps(test_metrics))


if __name__ == "__main__":
    main()
