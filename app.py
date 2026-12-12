from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from detector import AksaraLineDetector
from model_storage import resolve_model_directory, resolve_model_file
from preprocessing import preprocess_page
from recognizer import AksaraRecognizer
from translator import JavaneseTextTranslator

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = resolve_model_file(
    "DETECTOR_WEIGHTS",
    "DETECTOR_REPO_ID",
    "DETECTOR_FILENAME",
    ROOT / "weights" / "line_detector_best.pt",
)
if WEIGHTS is None:
    WEIGHTS = ROOT / "weights" / "line_detector_best.pt"
detector = AksaraLineDetector(WEIGHTS)
recognizer_checkpoint = resolve_model_file(
    "RECOGNIZER_CHECKPOINT",
    "RECOGNIZER_REPO_ID",
    "RECOGNIZER_FILENAME",
)
recognizer = AksaraRecognizer(recognizer_checkpoint) if recognizer_checkpoint else None
translation_model_dir = resolve_model_directory(
    "TRANSLATION_MODEL_DIR",
    "TRANSLATION_REPO_ID",
)
translator = (
    JavaneseTextTranslator(translation_model_dir)
    if translation_model_dir
    else None
)


def run_ocr(image, enhance=False):
    if image is None:
        return None, [], "Unggah gambar terlebih dahulu.", [], "[]"
    rgb = np.asarray(image.convert("RGB"))
    bgr = rgb[:, :, ::-1].copy()
    processed = preprocess_page(bgr) if enhance else bgr
    annotated, detections, mode = detector.detect(processed)
    annotated_rgb = annotated[:, :, ::-1]
    gallery = []
    payload = []
    table_rows = []
    unavailable = []
    if recognizer is None:
        unavailable.append("recognizer belum dikonfigurasi")
    if translator is None:
        unavailable.append("model transliterasi/terjemahan belum dikonfigurasi")

    for item in detections:
        crop_rgb = item["crop"][:, :, ::-1]
        crop_image = Image.fromarray(crop_rgb)
        gallery.append((crop_image, f"Baris {item['order']}"))
        recognition_text = ""
        recognition_score = None
        transliteration = ""
        translation = ""
        if recognizer is not None:
            recognition_text, recognition_score = (
                recognizer.predict_line_with_score(crop_image)
            )
        if translator is not None and recognition_text:
            transliteration = translator.transliterate(recognition_text)
            if transliteration:
                translation = translator.translate(transliteration)
        payload_item = {
            "order": item["order"],
            "bbox_xyxy": item["bbox_xyxy"],
            "class_id": item["class_id"],
            "class_name": item["class_name"],
            "confidence": item["confidence"],
            "recognition_text": recognition_text,
            "recognition_score": recognition_score,
            "transliteration": transliteration,
            "translation": translation,
        }
        payload.append(payload_item)
        table_rows.append([
            item["order"],
            recognition_text,
            transliteration,
            translation,
            recognition_score,
        ])
    status = f"Deteksi menemukan {len(detections)} baris. Metode: {mode}."
    if "fallback" in mode:
        status += " Fallback hanya estimasi berbasis proyeksi, bukan hasil model YOLO terlatih."
    if unavailable:
        status += " Belum tersedia: " + "; ".join(unavailable) + "."
    if translator is not None and translator.test_metrics:
        status += (
            " Model translasi: lihat test_metrics.json untuk metrik held-out; "
            "hasil belum terverifikasi pada foto/tulisan tim."
        )
    return (
        Image.fromarray(annotated_rgb),
        gallery,
        status,
        table_rows,
        json.dumps(payload, ensure_ascii=False, indent=2),
    )


with gr.Blocks(title="OCR Aksara Jawa") as demo:
    gr.Markdown("# OCR Aksara Jawa\nUnggah foto untuk mendeteksi baris, membaca aksara, mentransliterasi, dan menerjemahkan.")
    gr.Markdown(
        "**Checkpoint:** atur `DETECTOR_WEIGHTS`, `RECOGNIZER_CHECKPOINT` "
        "(arsip CRNN/PARSeq atau checkpoint hasil fine-tuning), dan "
        "`TRANSLATION_MODEL_DIR` sesuai model yang tersedia. Metrik dataset "
        "tidak menjamin akurasi pada foto kamera."
    )
    with gr.Row():
        input_image = gr.Image(type="pil", label="Foto Aksara Jawa")
        enhance = gr.Checkbox(value=False, label="Preprocessing kontras dan denoising")
    run_button = gr.Button("Proses gambar", variant="primary")
    output_image = gr.Image(type="pil", label="Bounding box")
    status = gr.Textbox(label="Status", interactive=False)
    crops = gr.Gallery(label="Potongan setiap baris", columns=2, height="auto")
    results = gr.Dataframe(
        headers=[
            "Baris",
            "Aksara Jawa",
            "Transliterasi Latin",
            "Terjemahan Indonesia",
            "Skor OCR (tidak terkalibrasi)",
        ],
        label="Hasil per baris",
        interactive=False,
    )
    output_json = gr.Code(label="JSON hasil deteksi", language="json")
    run_button.click(
        run_ocr,
        inputs=[input_image, enhance],
        outputs=[output_image, crops, status, results, output_json],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
