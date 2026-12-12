from __future__ import annotations

import cv2
import numpy as np


def preprocess_page(image: np.ndarray, denoise: bool = True) -> np.ndarray:
    """Preprocessing ringan untuk gambar halaman; output BGR uint8."""
    if image is None or image.size == 0:
        raise ValueError("Gambar kosong.")
    if image.ndim == 2:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if denoise:
        gray = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)
    # CLAHE membantu kontras lokal tanpa hard threshold yang bisa menghilangkan sandhangan.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
