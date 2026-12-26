"""Minimal API around the exported TB classifier.

    pip install -r api/requirements.txt
    uvicorn api.main:app --port 8000
    curl -F "file=@assets/sample-tb.png" http://localhost:8000/predict

The public demo on GitHub Pages does not use this service: it runs the same
model.onnx in the browser. This is for anyone who wants the model behind an
HTTP endpoint instead.
"""
import io
import os

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "model.onnx")
SIZE = 128
THRESHOLD = 0.5
MAX_BYTES = 12 * 1024 * 1024
MODEL_ID = "tb_cnn_128_int8"

_session = None


def session():
    global _session
    if _session is None:
        _session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    return _session


app = FastAPI(title="TB detection demo API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)


def preprocess(raw: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(raw)).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[None, ...]


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_ID}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        return JSONResponse({"error": "empty file"}, status_code=400)
    if len(raw) > MAX_BYTES:
        return JSONResponse({"error": "file larger than 12 MB"}, status_code=400)
    if file.content_type and not file.content_type.startswith("image/"):
        return JSONResponse({"error": "not an image"}, status_code=400)
    try:
        x = preprocess(raw)
    except Exception:
        return JSONResponse({"error": "could not read that file as an image"}, status_code=400)

    sess = session()
    inp = sess.get_inputs()[0].name
    prob = float(np.asarray(sess.run(None, {inp: x})[0]).reshape(-1)[0])

    return {
        "label": "tuberculosis" if prob >= THRESHOLD else "normal",
        "probability": round(prob, 4),
        "threshold": THRESHOLD,
        "model": MODEL_ID,
        "disclaimer": "Research demo, not a diagnostic tool.",
    }
