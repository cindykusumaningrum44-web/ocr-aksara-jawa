from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Anotasi manual bbox per baris untuk foto/scan nyata")
    parser.add_argument("image", help="Path gambar sumber")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--name", default="", help="Nama output tanpa ekstensi")
    args = parser.parse_args()

    source = Path(args.image).resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    image = cv2.imread(str(source))
    if image is None:
        raise ValueError("OpenCV tidak dapat membaca gambar.")

    print("Pilih satu rectangle untuk SETIAP BARIS tulisan.")
    print("Tekan ENTER/SPACE untuk menerima rectangle, ESC untuk selesai.")
    print("Ulangi pemilihan sampai semua baris ditandai.")
    boxes = []
    while True:
        roi = cv2.selectROI("Annotate one text line (ESC to finish)", image, fromCenter=False, showCrosshair=True)
        x, y, w, h = [int(v) for v in roi]
        if w <= 0 or h <= 0:
            break
        boxes.append((x, y, x + w, y + h))
        preview = image.copy()
        for i, (x1, y1, x2, y2) in enumerate(boxes, 1):
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(preview, str(i), (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 150, 0), 2)
        cv2.imshow("Annotated lines", preview)
        cv2.waitKey(1)
    cv2.destroyAllWindows()

    if not boxes:
        print("Tidak ada bbox. Tidak ada file disimpan.")
        return

    stem = args.name.strip() or source.stem
    if not re.fullmatch(r"[A-Za-z0-9._-]+", stem):
        raise ValueError("--name hanya boleh berisi huruf, angka, titik, garis bawah, dan strip.")
    image_dir = ROOT / "dataset" / "real" / "images" / args.split
    label_dir = ROOT / "dataset" / "real" / "labels" / args.split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    destination = image_dir / f"{stem}{source.suffix.lower()}"
    label_path = label_dir / f"{stem}.txt"
    if destination.exists() or label_path.exists():
        raise FileExistsError(
            f"Anotasi sudah ada untuk {stem!r}; pilih --name lain agar data lama tidak tertimpa."
        )
    shutil.copy2(source, destination)

    height, width = image.shape[:2]
    with label_path.open("w", encoding="utf-8") as f:
        for x1, y1, x2, y2 in boxes:
            cx = ((x1 + x2) / 2) / width
            cy = ((y1 + y2) / 2) / height
            bw = (x2 - x1) / width
            bh = (y2 - y1) / height
            f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
    print(f"Tersimpan: {destination}")
    print(f"Label: {label_path}")
    print(f"Jumlah baris dianotasi: {len(boxes)}")


if __name__ == "__main__":
    main()
