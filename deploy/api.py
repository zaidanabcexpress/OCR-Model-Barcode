"""HTTP service around BarcodeReader.

Run: uvicorn deploy.api:app --host 0.0.0.0 --port 8000
Env: BARCODE_WEIGHTS (default models/barcode_obb.onnx), BARCODE_CONF (default 0.2)
"""
import os
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from barcode_ocr.pipeline import BarcodeReader

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = os.environ.get("BARCODE_WEIGHTS", str(ROOT / "models" / "barcode_obb.onnx"))
MAX_BYTES = 15 * 1024 * 1024

app = FastAPI(title="Barcode OCR")
reader = BarcodeReader(WEIGHTS, conf=float(os.environ.get("BARCODE_CONF", "0.2")))


@app.get("/health")
def health():
    return {"ok": True, "weights": Path(WEIGHTS).name}


# Plain def: FastAPI runs it in a worker thread, so the event loop is not blocked by CPU work.
@app.post("/read")
def read(image: UploadFile = File(...), fast: bool = False):
    data = image.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image too large")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "cannot decode image")
    return {"barcodes": [r.to_dict() for r in reader.read(img, deep=not fast)]}
