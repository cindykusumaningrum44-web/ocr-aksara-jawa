from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

from ocr_model import normalize_text


def load_paired_rows(
    metadata_paths: list[str | Path],
    target_column: str,
    languages: set[str] | None = None,
) -> list[dict[str, str | Path]]:
    rows: list[dict[str, str | Path]] = []
    seen_images: set[Path] = set()
    allowed_languages = (
        {language.casefold() for language in languages}
        if languages is not None
        else None
    )

    for metadata_path in metadata_paths:
        csv_path = Path(metadata_path).resolve()
        if not csv_path.is_file():
            raise FileNotFoundError(f"Metadata tidak ditemukan: {csv_path}")
        with csv_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            required = {"filename", "transcription", target_column}
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"{csv_path.name} tidak memiliki kolom: "
                    + ", ".join(sorted(missing))
                )
            for row_number, row in enumerate(reader, start=2):
                language = str(row.get("lang", "")).strip().casefold()
                if (
                    allowed_languages is not None
                    and language
                    and language not in allowed_languages
                ):
                    continue
                text = normalize_text(row.get(target_column, ""))
                transcription = normalize_text(row.get("transcription", ""))
                filename = str(row.get("filename", "")).strip()
                if not text or not transcription or not filename:
                    continue

                image_path = Path(filename)
                if not image_path.is_absolute():
                    image_path = csv_path.parent / "images" / image_path
                image_path = image_path.resolve()
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"Gambar tidak ditemukan pada {csv_path.name}:{row_number}: "
                        f"{image_path}"
                    )
                if image_path in seen_images:
                    continue
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                except OSError as error:
                    raise ValueError(
                        f"Gambar tidak valid pada {csv_path.name}:{row_number}: "
                        f"{image_path}"
                    ) from error

                explicit_group = str(
                    row.get("document_id") or row.get("source_group") or ""
                ).strip()
                group = (
                    explicit_group
                    if explicit_group
                    else f"{csv_path.parent.name}:{transcription}"
                )
                rows.append({
                    "image_path": image_path,
                    "transcription": transcription,
                    "transliteration": normalize_text(row.get("transliteration", "")),
                    "translation": normalize_text(row.get("translation", "")),
                    "text": text,
                    "group": f"{csv_path.parent.name}:{group}",
                })
                seen_images.add(image_path)

    if len(rows) < 3:
        raise ValueError(
            f"Data berpasangan yang valid hanya {len(rows)} contoh; "
            "setidaknya perlu 3 grup sumber untuk train/validasi/test."
        )
    return rows


def grouped_split(
    rows: list[dict[str, str | Path]],
    seed: int = 2026,
) -> dict[str, list[int]]:
    parents = list(range(len(rows)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int):
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    token_owner: dict[str, int] = {}
    for index, row in enumerate(rows):
        tokens = [f"source:{row.get('group', '')}"]
        transcription = normalize_text(str(row.get("transcription", "")))
        if transcription:
            tokens.append(f"text:{transcription}")
        for token in tokens:
            if token in token_owner:
                union(index, token_owner[token])
            else:
                token_owner[token] = index

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(rows)):
        groups[find(index)].append(index)
    if len(groups) < 3:
        raise ValueError(
            "Perlu minimal 3 grup independen agar train/validasi/test terpisah."
        )

    group_items = list(groups.items())
    random.Random(seed).shuffle(group_items)
    targets = {
        "train": len(rows) * 0.70,
        "val": len(rows) * 0.15,
        "test": len(rows) * 0.15,
    }
    result: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for position, (_, indices) in enumerate(group_items):
        remaining_groups = len(group_items) - position
        empty_splits = [name for name, assigned in result.items() if not assigned]
        if len(empty_splits) == remaining_groups:
            selected = empty_splits[0]
        else:
            selected = max(
                result,
                key=lambda name: targets[name] - len(result[name]),
            )
        result[selected].extend(indices)

    if any(not result[name] for name in ("train", "val", "test")):
        raise ValueError("Split grouped tidak menghasilkan tiga subset yang tidak kosong.")
    return result


def assert_group_disjoint(
    rows: list[dict[str, str | Path]],
    split: dict[str, list[int]],
) -> None:
    tokens_by_split: dict[str, set[str]] = {}
    for name, indices in split.items():
        tokens: set[str] = set()
        for index in indices:
            row = rows[index]
            group = str(row.get("group", "")).strip()
            transcription = normalize_text(
                str(row.get("transcription", ""))
            )
            if group:
                tokens.add(f"source:{group}")
            if transcription:
                tokens.add(f"text:{transcription}")
        tokens_by_split[name] = tokens
    names = list(tokens_by_split)
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1:]:
            overlap = tokens_by_split[left_name] & tokens_by_split[right_name]
            if overlap:
                raise AssertionError(
                    f"Split {left_name}/{right_name} berbagi grup sumber atau transkripsi."
                )
