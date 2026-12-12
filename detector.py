from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


class AksaraLineDetector:
    """Deteksi satu bounding box untuk setiap baris teks.

    Jika checkpoint YOLO tersedia, gunakan YOLO. Jika belum ada, fallback
    proyeksi horizontal hanya untuk demonstrasi/debugging, bukan model terlatih.
    """

    def __init__(self, weights: str | Path = "weights/line_detector_best.pt", conf: float = 0.20, use_fallback: bool = True):
        self.weights = Path(weights)
        self.conf = conf
        self.model = None
        if self.weights.exists():
            from ultralytics import YOLO
            self.model = YOLO(str(self.weights))
        self.use_fallback = use_fallback

    def detect(self, image: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]], str]:
        if image is None or image.size == 0:
            raise ValueError("Input image kosong.")
        if self.model is not None:
            result = self.model.predict(image, conf=self.conf, verbose=False)[0]
            boxes = []
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    score = float(box.conf[0])
                    boxes.append((x1, y1, x2, y2, score))
            boxes.sort(key=lambda b: (b[1], b[0]))
            source = "YOLO trained checkpoint"
        elif self.use_fallback:
            boxes = [(x1, y1, x2, y2, 0.0) for x1, y1, x2, y2 in self._projection_fallback(image)]
            source = "fallback horizontal projection (bukan model terlatih)"
        else:
            raise FileNotFoundError(f"Checkpoint detector tidak ditemukan: {self.weights}")

        h, w = image.shape[:2]
        crops = []
        for index, (x1, y1, x2, y2, score) in enumerate(boxes, start=1):
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            crops.append({
                "order": index,
                "bbox_xyxy": [x1, y1, x2, y2],
                "class_id": 0,
                "class_name": "text_line",
                "confidence": round(score, 5),
                "crop": image[y1:y2, x1:x2].copy(),
                "recognition_text": "",
            })
        return self._draw(image, crops), crops, source

    @staticmethod
    def _projection_fallback(image: np.ndarray) -> list[tuple[int, int, int, int]]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        # Adaptive threshold works better than a global threshold for uneven lighting.
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)
        row_projection = np.sum(binary > 0, axis=1)
        threshold = max(2, int(image.shape[1] * 0.004))
        active = row_projection > threshold
        # Bridge small vertical gaps between accents belonging to the same line.
        kernel = np.ones(5, dtype=np.uint8)
        active = np.convolve(active.astype(np.uint8), kernel, mode="same") > 0
        segments = []
        start = None
        for y, flag in enumerate(active):
            if flag and start is None:
                start = y
            elif not flag and start is not None:
                if y - start >= 4:
                    segments.append((start, y))
                start = None
        if start is not None and len(active) - start >= 4:
            segments.append((start, len(active)))
        if not segments:
            return []
        # Merge overlapping/nearby segments; keep a modest margin around each line.
        merged = []
        for y1, y2 in segments:
            if merged and y1 - merged[-1][1] <= 3:
                merged[-1] = (merged[-1][0], y2)
            else:
                merged.append((y1, y2))
        h, w = gray.shape[:2]
        output = []
        for y1, y2 in merged:
            pad = max(3, int((y2 - y1) * 0.12))
            top, bottom = max(0, y1 - pad), min(h, y2 + pad)
            # Trim horizontal whitespace using foreground columns in this row band.
            band = binary[top:bottom, :]
            cols = np.where(np.sum(band > 0, axis=0) > 0)[0]
            if len(cols) == 0:
                continue
            xpad = max(4, int((cols[-1] - cols[0] + 1) * 0.015))
            left, right = max(0, int(cols[0]) - xpad), min(w, int(cols[-1]) + 1 + xpad)
            output.append((left, top, right, bottom))
        return output

    @staticmethod
    def _draw(image: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
        canvas = image.copy()
        for item in detections:
            x1, y1, x2, y2 = item["bbox_xyxy"]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 180, 70), 2)
            cv2.putText(canvas, f"Line {item['order']}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 120, 40), 2, cv2.LINE_AA)
        return canvas
