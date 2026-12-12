
import argparse
import csv
import io
import requests

from pathlib import Path
from PIL import Image
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "dataset" / "raw" / "nusaaksara"
IMAGE_DIR = OUTPUT / "images"


def read_image(image_value, session):
    if isinstance(image_value, dict):
        if image_value.get("bytes"):
            source = io.BytesIO(image_value["bytes"])
        elif image_value.get("path"):
            source = image_value["path"]
        else:
            raise ValueError("Path/bytes gambar tidak ditemukan")
    elif isinstance(image_value, str) and image_value.startswith(("http://", "https://")):
        with session.get(image_value, timeout=30) as response:
            response.raise_for_status()
            source = io.BytesIO(response.content)
    else:
        source = image_value

    with Image.open(source) as image:
        return image.convert("RGB")


def main():
    parser = argparse.ArgumentParser(
        description="Unduh gambar dan metadata dari NusaAksara/OCRData."
    )
    parser.add_argument(
        "--languages",
        default="jawa",
        help="Label lang dipisahkan koma (default: jawa); gunakan 'all' untuk semua label.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Batas jumlah contoh setelah filter bahasa; 0 berarti tanpa batas.",
    )
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit harus 0 atau lebih.")

    selected_languages = {
        language.strip().casefold()
        for language in args.languages.split(",")
        if language.strip()
    }
    if not selected_languages:
        parser.error("--languages harus berisi satu atau lebih label.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("NusaAksara/OCRData", split="train")
    print("Kolom:", ds.column_names)

    required_columns = {
        "image_path",
        "transcription",
        "transliteration",
        "translation",
        "lang",
    }
    missing_columns = required_columns.difference(ds.column_names)
    if missing_columns:
        raise ValueError(
            "Kolom dataset tidak sesuai; tidak ditemukan: "
            + ", ".join(sorted(missing_columns))
        )

    if "all" not in selected_languages:
        ds = ds.filter(
            lambda row: str(row["lang"]).casefold() in selected_languages
        )

    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    print(f"Jumlah data terpilih: {len(ds)}")

    session = requests.Session()
    metadata = []
    errors = []

    with session:
        for i, row in enumerate(ds):
            image_value = row["image_path"]

            try:
                image = read_image(image_value, session)
                filename = f"{i:06d}.png"
                image.save(IMAGE_DIR / filename)

                metadata.append({
                    "filename": filename,
                    "transcription": row["transcription"],
                    "transliteration": row["transliteration"],
                    "translation": row["translation"],
                    "lang": row["lang"],
                })
            except (requests.RequestException, OSError, ValueError) as error:
                errors.append({
                    "row_index": i,
                    "image_path": str(image_value),
                    "error": str(error),
                })
                print(f"Data {i} gagal diunduh/dibaca: {error}")

            if (i + 1) % 100 == 0:
                print(f"Progress: {i + 1}/{len(ds)}")

    with open(
        OUTPUT / "metadata.csv",
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "transcription",
                "transliteration",
                "translation",
                "lang",
            ],
        )
        writer.writeheader()
        writer.writerows(metadata)

    with open(
        OUTPUT / "download_errors.csv",
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["row_index", "image_path", "error"],
        )
        writer.writeheader()
        writer.writerows(errors)

    print("Download selesai.")
    print("Jumlah gambar:", len(metadata))
    print("Jumlah gagal:", len(errors))
    print("Metadata:", OUTPUT / "metadata.csv")
    if errors:
        print("Daftar kegagalan:", OUTPUT / "download_errors.csv")

    if not metadata:
        raise RuntimeError(
            "Tidak ada gambar berhasil diunduh. Periksa label bahasa, koneksi, "
            "dan download_errors.csv."
        )


if __name__ == "__main__":
    main()
