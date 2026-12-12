from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Train YOLO line detector")
    parser.add_argument("--model", default="yolov8n.pt", help="Model awal Ultralytics atau path checkpoint")
    parser.add_argument("--data-yaml", type=Path, default=ROOT / "dataset" / "data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument(
        "--device",
        default="auto",
        help="'auto', '0' untuk GPU pertama, atau 'cpu'.",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        help="Lanjutkan run terakhir; opsional berikan path ke last.pt.",
    )
    args = parser.parse_args()

    data_yaml = args.data_yaml.resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Konfigurasi dataset tidak ditemukan: {data_yaml}")

    if args.resume:
        run_dir = ROOT / "runs" / "detect" / "aksara_jawa_line_detector"
        checkpoint = (
            run_dir / "weights" / "last.pt"
            if args.resume == "auto"
            else Path(args.resume).resolve()
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint untuk resume tidak ditemukan: {checkpoint}")
        model = YOLO(str(checkpoint))
        model.train(resume=True)
    else:
        device = (
            ("0" if torch.cuda.is_available() else "cpu")
            if args.device.casefold() == "auto"
            else args.device
        )
        model = YOLO(args.model)
        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            workers=args.workers,
            patience=args.patience,
            project=str(ROOT / "runs" / "detect"),
            name="aksara_jawa_line_detector",
            exist_ok=True,
            plots=True,
            verbose=True,
        )
    run_dir = Path(model.trainer.save_dir)
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Checkpoint best.pt tidak ditemukan di {best}")
    destination = ROOT / "weights" / "line_detector_best.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, destination)
    print("Best checkpoint disalin ke:", destination)
    print("Ingat: yolov8n.pt adalah bobot pretrained umum, bukan pretrained khusus Aksara Jawa.")


if __name__ == "__main__":
    main()