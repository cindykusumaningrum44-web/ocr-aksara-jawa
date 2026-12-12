from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Evaluasi checkpoint detector pada split beranotasi."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=ROOT / "weights" / "line_detector_best.pt",
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=ROOT / "dataset" / "data_real.yaml",
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test",
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    weights = args.weights.resolve()
    data_yaml = args.data_yaml.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {weights}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Konfigurasi data tidak ditemukan: {data_yaml}")

    import yaml

    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if args.split not in data:
        raise ValueError(
            f"Split {args.split!r} tidak didefinisikan di {data_yaml}. "
            "Untuk evaluasi test nyata, anotasi data dengan --split test "
            "lalu jalankan scripts/build_real_data_yaml.py."
        )
    device = args.device
    if device == "auto":
        import torch

        device = "0" if torch.cuda.is_available() else "cpu"

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        device=device,
        plots=True,
        verbose=True,
    )
    print(
        f"Evaluasi {args.split} selesai. "
        f"mAP50={metrics.box.map50:.4f}; "
        f"mAP50-95={metrics.box.map:.4f}"
    )


if __name__ == "__main__":
    main()
