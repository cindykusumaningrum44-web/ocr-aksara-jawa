
import argparse
from collections import Counter
from datasets import load_dataset
from PIL import Image
import io


DATASET_ID = "NusaAksara/OCRData"


def inspect_image(image_value):
    """Memeriksa ukuran dan format gambar."""

    try:
        if isinstance(image_value, Image.Image):
            image = image_value

        elif isinstance(image_value, dict):
            if image_value.get("bytes"):
                image = Image.open(
                    io.BytesIO(image_value["bytes"])
                )
            elif image_value.get("path"):
                image = Image.open(image_value["path"])
            else:
                return "Format gambar tidak dikenali"

        elif isinstance(image_value, str):
            image = Image.open(image_value)

        else:
            return f"Tipe tidak didukung: {type(image_value)}"

        return {
            "format": image.format,
            "mode": image.mode,
            "size": image.size,
            "width": image.width,
            "height": image.height
        }

    except Exception as error:
        return f"Gagal membaca gambar: {error}"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        default="train"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0
    )

    args = parser.parse_args()

    print("=" * 60)
    print("NUSAAKSARA DATASET INSPECTION")
    print("=" * 60)

    # Load dataset
    print("\n[1] Loading dataset...")

    dataset = load_dataset(
        DATASET_ID,
        split=args.split
    )

    print("Dataset berhasil dimuat.")

    # Dataset information
    print("\n[2] Dataset information")

    print("Dataset ID :", DATASET_ID)
    print("Split      :", args.split)
    print("Total data :", len(dataset))
    print("Columns    :", dataset.column_names)

    # Language distribution
    print("\n[3] Language distribution")

    if "lang" in dataset.column_names:
        languages = Counter(
            str(value)
            for value in dataset["lang"]
        )

        for language, count in languages.most_common():
            percentage = count / len(dataset) * 100

            print(
                f"{language}: {count} "
                f"({percentage:.2f}%)"
            )
    else:
        print("Kolom lang tidak ditemukan.")

    # Inspect sample
    sample_count = (
        min(args.limit, len(dataset))
        if args.limit > 0
        else min(5, len(dataset))
    )

    print("\n[4] Sample inspection")

    for index in range(sample_count):
        row = dataset[index]

        print("\n" + "-" * 60)
        print(f"SAMPLE {index + 1}")

        for column in dataset.column_names:

            if column in ("image", "image_path", "image_url"):
                continue

            print(
                f"{column}: {row[column]}"
            )

        # Inspect image column
        image_column = next(
            (
                column
                for column in (
                    "image",
                    "image_path",
                    "image_url"
                )
                if column in dataset.column_names
            ),
            None
        )

        if image_column:
            print("\nImage information:")

            print(
                inspect_image(row[image_column])
            )

    print("\n" + "=" * 60)
    print("INSPECTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
