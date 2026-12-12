from __future__ import annotations

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def verify_split(split: str, required: bool) -> bool:
    image_dir = DATASET_DIR / "real" / "images" / split
    label_dir = DATASET_DIR / "real" / "labels" / split
    if not image_dir.is_dir() or not label_dir.is_dir():
        if required:
            raise FileNotFoundError(
                f"Folder anotasi {split} belum tersedia. Anotasikan foto nyata "
                f"dengan scripts/annotate_lines.py --split {split}."
            )
        return False

    images = {
        image.stem
        for image in image_dir.iterdir()
        if image.is_file() and image.suffix.casefold() in IMAGE_EXTENSIONS
    }
    labels = {path.stem for path in label_dir.glob("*.txt")}
    if not images:
        if required:
            raise ValueError(f"Tidak ada gambar nyata pada split {split}.")
        return False
    missing_labels = images - labels
    missing_images = labels - images
    if missing_labels or missing_images:
        raise ValueError(
            f"Anotasi split {split} tidak berpasangan: "
            f"{len(missing_labels)} gambar tanpa label, "
            f"{len(missing_images)} label tanpa gambar."
        )
    return True


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Buat konfigurasi YOLO yang menggabungkan halaman sintetis dan "
            "anotasi foto nyata tanpa memasukkan test set ke training."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATASET_DIR / "data_real.yaml",
    )
    args = parser.parse_args()

    synthetic_train = DATASET_DIR / "pages" / "images" / "train"
    synthetic_val = DATASET_DIR / "pages" / "images" / "val"
    for folder in (synthetic_train, synthetic_val):
        if not folder.is_dir() or not any(
            path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
            for path in folder.iterdir()
        ):
            raise FileNotFoundError(
                f"Data sintetis belum lengkap: {folder}. Jalankan "
                "scripts/build_detection_pages.py terlebih dahulu."
            )

    verify_split("train", required=True)
    verify_split("val", required=True)
    has_test = verify_split("test", required=False)
    data = {
        "path": ".",
        "train": [
            "pages/images/train",
            "real/images/train",
        ],
        "val": [
            "pages/images/val",
            "real/images/val",
        ],
        "names": {0: "text_line"},
    }
    if has_test:
        data["test"] = ["real/images/test"]

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print("Konfigurasi tersimpan:", output)
    print("Train/validasi: data sintetis + foto nyata.")
    print(
        "Test foto nyata:",
        "tersedia" if has_test else "belum dianotasi; test tidak dibuat",
    )


if __name__ == "__main__":
    main()
