from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "dataset" / "raw" / "nusaaksara"
PAGE_DIR = ROOT / "dataset" / "pages"



def load_sources():
    metadata = RAW_DIR / "metadata.csv"

    if not metadata.exists():
        raise FileNotFoundError(
            f"Metadata tidak ditemukan: {metadata}"
        )

    items = []

    with metadata.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        if "filename" not in (reader.fieldnames or []):
            raise ValueError(
                f"Kolom filename tidak ditemukan. "
                f"Kolom tersedia: {reader.fieldnames}"
            )

        for row in reader:
            p = RAW_DIR / "images" / row["filename"]

            if p.exists():
                items.append(p)

    print(f"Jumlah gambar valid: {len(items)}")

    if len(items) < 5:
        raise RuntimeError(
            f"Sumber gambar hanya {len(items)}. "
            "Perlu minimal 5 gambar untuk membuat split sintetis."
        )

    return items


def make_page(source_paths, rng, min_lines, max_lines, width, margin, gap):
    count = rng.randint(min_lines, max_lines)
    chosen = rng.sample(source_paths, k=min(count, len(source_paths)))
    rows = []
    target_width = width - 2 * margin
    for path in chosen:
        img = Image.open(path).convert("RGB")
        # Resize proporsional agar lebar tidak melebihi area halaman.
        scale = min(target_width / max(1, img.width), 1.0)
        if scale < 1:
            img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.Resampling.LANCZOS)
        # Variasi ringan pada citra sumber; tidak mengubah urutan glyph.
        if rng.random() < 0.25:
            img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.2))
        rows.append(img)

    heights = [im.height for im in rows]
    page_h = margin * 2 + sum(heights) + gap * (len(rows) - 1)
    page = Image.new("RGB", (width, page_h), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    boxes = []
    y = margin
    for im in rows:
        # Posisi x sedikit bervariasi, namun tetap di dalam margin.
        max_x = max(margin, width - margin - im.width)
        x = rng.randint(margin, max_x) if max_x > margin else margin
        page.paste(im, (x, y))
        # Bounding box mengelilingi gambar baris sumber; ada padding kecil.
        x1 = max(0, x - 3)
        y1 = max(0, y - 3)
        x2 = min(width, x + im.width + 3)
        y2 = min(page_h, y + im.height + 3)
        boxes.append((x1, y1, x2, y2))
        y += im.height + gap

    # Variasi latar dan noise ringan, tetap menjaga label bbox valid.
    arr = np.asarray(page).copy()
    if rng.random() < 0.35:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, rng.uniform(1.0, 4.0), arr.shape)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr), boxes


def yolo_line(box, image_w, image_h):
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2) / image_w
    cy = ((y1 + y2) / 2) / image_h
    w = (x2 - x1) / image_w
    h = (y2 - y1) / image_h
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def main():
    parser = argparse.ArgumentParser(description="Membuat halaman sintetis dan anotasi YOLO untuk deteksi baris")
    parser.add_argument("--pages", type=int, default=2500, help="Jumlah halaman train")
    parser.add_argument("--val-pages", type=int, default=400)
    parser.add_argument("--min-lines", type=int, default=2)
    parser.add_argument("--max-lines", type=int, default=6)
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--margin", type=int, default=40)
    parser.add_argument("--gap", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.pages < 1 or args.val_pages < 1 or args.min_lines < 1 or args.max_lines < args.min_lines:
        raise ValueError("Jumlah halaman/baris tidak valid.")

    sources = load_sources()
    rng = random.Random(args.seed)
    rng.shuffle(sources)
    # Pisahkan sumber terlebih dahulu untuk mengurangi kebocoran gambar identik antarsplit.
    val_source_count = max(1, int(len(sources) * 0.2))
    val_sources = sources[:val_source_count]
    train_sources = sources[val_source_count:]
    if len(train_sources) < 2:
        raise RuntimeError("Tidak cukup gambar train setelah split sumber.")

    for split in ("train", "val"):
        (PAGE_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (PAGE_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    jobs = [("train", i, train_sources) for i in range(args.pages)] + [("val", i, val_sources) for i in range(args.val_pages)]
    for split, idx, split_sources in jobs:
        local_rng = random.Random(args.seed + (0 if split == "train" else 10_000_000) + idx)
        page, boxes = make_page(split_sources, local_rng, args.min_lines, args.max_lines, args.width, args.margin, args.gap)
        stem = f"{split}_{idx:06d}"
        image_path = PAGE_DIR / "images" / split / f"{stem}.jpg"
        label_path = PAGE_DIR / "labels" / split / f"{stem}.txt"
        page.save(image_path, quality=95)
        with label_path.open("w", encoding="utf-8") as f:
            for box in boxes:
                f.write(yolo_line(box, page.width, page.height) + "\n")
        if (idx + 1) % 250 == 0:
            print(f"{split}: {idx + 1}")

    print("Selesai membuat dataset detector:", PAGE_DIR)
    print("PENTING: ini data sintetis. Evaluasi akhir harus menggunakan foto asli dengan bbox anotasi manual.")


if __name__ == "__main__":
    main()
