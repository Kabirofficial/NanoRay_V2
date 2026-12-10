import io
from PIL import Image
from fastapi.testclient import TestClient
from deploy.app import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_predict_valid_image():
    img = Image.new("RGB", (224, 224), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    res = client.post("/predict", files={"file": ("sample.png", buf, "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert body["prediction"] in ["Normal", "Pneumonia"]
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["cpu_latency_ms"] > 0


def test_predict_rejects_non_image():
    res = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert res.status_code == 400