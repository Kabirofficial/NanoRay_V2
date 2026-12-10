import io
import time
import numpy as np
import onnxruntime as ort
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse

app = FastAPI(title="NanoRay V2 Edge API", version="2.0.0")

MODEL_PATH = "models/nanoray_v2_int8.onnx"
IMG_SIZE = 224
CLASS_NAMES = ["Normal", "Pneumonia"]

session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])


def preprocess(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


@app.get("/", response_class=HTMLResponse)
def demo_ui():
    return """
    <!DOCTYPE html>
    <html>
    <head>
      <title>NanoRay V2 Edge Demo</title>
      <style>
        body { font-family: system-ui, sans-serif; max-width: 560px; margin: 48px auto; padding: 0 16px; color: #111; }
        .card { border: 1px solid #ddd; border-radius: 10px; padding: 20px; }
        button { background: #111; color: #fff; border: 0; padding: 10px 16px; border-radius: 6px; cursor: pointer; }
        pre { background: #f6f8fa; padding: 12px; border-radius: 6px; overflow-x: auto; }
        .note { font-size: 12px; color: #666; margin-top: 16px; }
      </style>
    </head>
    <body>
      <h2>NanoRay V2 — INT8 Edge X-Ray Inference</h2>
      <div class="card">
        <input type="file" id="fileInput" accept="image/*" />
        <button onclick="runPredict()">Analyze X-Ray</button>
        <pre id="output">Upload a chest X-ray PNG/JPG to run ONNX INT8 inference...</pre>
      </div>
      <p class="note">Research prototype only — not for clinical diagnosis.</p>
      <script>
        async function runPredict() {
          const input = document.getElementById('fileInput');
          if (!input.files.length) return;
          const form = new FormData();
          form.append('file', input.files[0]);
          const res = await fetch('/predict', { method: 'POST', body: form });
          const data = await res.json();
          document.getElementById('output').textContent = JSON.stringify(data, null, 2);
        }
      </script>
    </body>
    </html>
    """


@app.get("/health")
def health():
    return {"status": "ok", "quantization": "INT8", "model": MODEL_PATH}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    tensor = preprocess(await file.read())
    t0 = time.perf_counter()
    logits = session.run(None, {"input": tensor})[0][0]
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    exp = np.exp(logits - np.max(logits))
    probs = exp / exp.sum()
    idx = int(np.argmax(probs))

    return {
        "prediction": CLASS_NAMES[idx],
        "confidence": round(float(probs[idx]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(CLASS_NAMES, probs)},
        "cpu_latency_ms": latency_ms,
    }