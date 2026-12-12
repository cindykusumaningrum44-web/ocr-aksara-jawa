from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ocr_model import normalize_text  # noqa: E402
from training_data import (  # noqa: E402
    assert_group_disjoint,
    grouped_split,
    load_paired_rows,
)
from translator import TASK_PREFIXES  # noqa: E402


class TranslationDataset(Dataset):
    def __init__(self, examples, indices, tokenizer):
        self.examples = examples
        self.indices = indices
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        example = self.examples[self.indices[item]]
        source = TASK_PREFIXES[example["task"]] + example["source"]
        encoded = self.tokenizer(
            source,
            truncation=True,
            max_length=256,
        )
        labels = self.tokenizer(
            text_target=example["target"],
            truncation=True,
            max_length=256,
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": labels["input_ids"],
        }


def collate_batch(batch, tokenizer):
    model_inputs = [
        {
            "input_ids": item["input_ids"],
            "attention_mask": item["attention_mask"],
        }
        for item in batch
    ]
    padded = tokenizer.pad(model_inputs, return_tensors="pt")
    max_length = max(len(item["labels"]) for item in batch)
    labels = torch.full((len(batch), max_length), -100, dtype=torch.long)
    for index, item in enumerate(batch):
        labels[index, :len(item["labels"])] = torch.tensor(
            item["labels"],
            dtype=torch.long,
        )
    padded["labels"] = labels
    return padded


def score_predictions(predictions, references, task):
    import sacrebleu

    if not references:
        return {"chrf": 0.0, "bleu": 0.0, "samples": 0}
    if task == "transliterate":
        predictions = [value.casefold() for value in predictions]
        references = [value.casefold() for value in references]
    return {
        "chrf": sacrebleu.corpus_chrf(predictions, [references]).score,
        "bleu": sacrebleu.corpus_bleu(predictions, [references]).score,
        "samples": len(references),
    }


def evaluate(model, loader, examples, indices, tokenizer, device):
    model.eval()
    predictions: dict[str, list[str]] = {
        "transliterate": [],
        "translate": [],
    }
    references: dict[str, list[str]] = {
        "transliterate": [],
        "translate": [],
    }
    cursor = 0
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=192,
                num_beams=4,
            )
            decoded = tokenizer.batch_decode(
                generated,
                skip_special_tokens=True,
            )
            batch_indices = indices[cursor:cursor + len(decoded)]
            for prediction, example_index in zip(decoded, batch_indices):
                example = examples[example_index]
                task = example["task"]
                predictions[task].append(normalize_text(prediction).strip())
                references[task].append(
                    normalize_text(example["target"]).strip()
                )
            cursor += len(decoded)

    metrics = {
        task: score_predictions(predictions[task], references[task], task)
        for task in predictions
    }
    populated = [
        values["chrf"]
        for values in metrics.values()
        if values["samples"]
    ]
    metrics["macro_chrf"] = sum(populated) / len(populated) if populated else 0.0
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune a ByT5 model for paired Javanese-script transliteration "
            "and Indonesian translation."
        )
    )
    parser.add_argument("--metadata", action="append", required=True)
    parser.add_argument("--model-name", default="google/byt5-small")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "weights" / "translation",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.00005)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--languages", default="jawa,jav")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch-size, dan learning-rate harus positif.")
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        import sacrebleu
    except ImportError as error:
        raise RuntimeError(
            "Paket transformers dan sacrebleu diperlukan. Instal requirements.txt."
        ) from error

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    language_values = {
        value.strip().casefold()
        for value in args.languages.split(",")
        if value.strip()
    }
    languages = None if "all" in language_values else language_values
    paired_rows = load_paired_rows(
        args.metadata,
        target_column="translation",
        languages=languages,
    )
    paired_rows = [
        row for row in paired_rows
        if str(row["transliteration"]).strip()
        and str(row["translation"]).strip()
    ]
    if len(paired_rows) < 3:
        raise ValueError(
            "Pasangan transliteration/translation valid kurang dari 3."
        )

    examples = []
    for row in paired_rows:
        examples.append({
            "group": row["group"],
            "transcription": row["transcription"],
            "task": "transliterate",
            "source": normalize_text(str(row["transcription"])),
            "target": normalize_text(str(row["transliteration"])),
        })
        examples.append({
            "group": row["group"],
            "transcription": row["transcription"],
            "task": "translate",
            "source": normalize_text(str(row["transliteration"])),
            "target": normalize_text(str(row["translation"])),
        })
    split = grouped_split(examples, seed=args.seed)
    assert_group_disjoint(examples, split)
    group_sets = {
        name: {str(examples[index]["group"]) for index in indices}
        for name, indices in split.items()
    }
    if (
        group_sets["train"] & group_sets["val"]
        or group_sets["train"] & group_sets["test"]
        or group_sets["val"] & group_sets["test"]
    ):
        raise AssertionError("Grup sumber bocor melintasi split translasi.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print(
            "Peringatan: ByT5-small lambat dilatih pada CPU. Untuk eksperimen "
            "ini, GPU Colab/Kaggle disarankan.",
            flush=True,
        )
    model.to(device)

    loaders = {}
    for name in ("train", "val", "test"):
        dataset = TranslationDataset(examples, split[name], tokenizer)
        loaders[name] = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=name == "train",
            num_workers=args.workers,
            collate_fn=lambda batch: collate_batch(batch, tokenizer),
            pin_memory=torch.cuda.is_available(),
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "grouping": "document_id/source_group/transcription",
                "counts": {name: len(indices) for name, indices in split.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    best_score = float("-inf")
    stale_epochs = 0
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in loaders["train"]:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Loss translasi tidak finite pada epoch {epoch + 1}."
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            steps += 1

        validation = evaluate(
            model,
            loaders["val"],
            examples,
            split["val"],
            tokenizer,
            device,
        )
        average_loss = total_loss / max(1, steps)
        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"loss={average_loss:.4f} "
            f"val_macro_CHRF={validation['macro_chrf']:.2f} "
            f"translit_CHRF={validation['transliterate']['chrf']:.2f} "
            f"translation_CHRF={validation['translate']['chrf']:.2f}",
            flush=True,
        )
        if validation["macro_chrf"] > best_score:
            best_score = validation["macro_chrf"]
            stale_epochs = 0
            model.save_pretrained(output_dir, safe_serialization=True)
            tokenizer.save_pretrained(output_dir)
            (output_dir / "validation_metrics.json").write_text(
                json.dumps(validation, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            print(f"Early stopping setelah {args.patience} epoch tanpa perbaikan.")
            break

    del model
    model = AutoModelForSeq2SeqLM.from_pretrained(output_dir).to(device)
    test_metrics = evaluate(
        model,
        loaders["test"],
        examples,
        split["test"],
        tokenizer,
        device,
    )
    test_metrics["model_name"] = args.model_name
    test_metrics["test_group_count"] = len(group_sets["test"])
    test_metrics["quality_note"] = (
        "Metrics are from the held-out NusaAksara split. Verify on independently "
        "collected real handwriting before claiming production accuracy."
    )
    (output_dir / "test_metrics.json").write_text(
        json.dumps(test_metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Model translasi tersimpan:", output_dir)
    print("Held-out metrics:", json.dumps(test_metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
