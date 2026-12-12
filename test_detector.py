import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detector import AksaraLineDetector
from preprocessing import preprocess_page


def test_preprocess_shape():
    image = np.full((120, 300, 3), 255, dtype=np.uint8)
    result = preprocess_page(image)
    assert result.shape == image.shape


def test_detector_returns_expected_types():
    image = np.full((180, 400, 3), 255, dtype=np.uint8)
    # Garis-garis gelap simulasi baris teks.
    for y in (35, 85, 135):
        image[y:y + 5, 40:350] = 0
    detector = AksaraLineDetector(weights=ROOT / "weights" / "not_existing.pt")
    annotated, detections, mode = detector.detect(image)
    assert annotated.shape == image.shape
    assert isinstance(detections, list)
    assert isinstance(mode, str)
