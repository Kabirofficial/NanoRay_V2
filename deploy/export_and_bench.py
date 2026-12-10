import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models
import onnxruntime as ort
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantType,
    QuantFormat,
)

WEIGHTS_PATH = "models/nanoray_distilled.pth"
VAL_CSV = "data/val_split.csv"
IMG_DIR = "data/processed_pngs"
FP32_ONNX = "models/nanoray_v2_fp32.onnx"
INT8_ONNX = "models/nanoray_v2_int8.onnx"
IMG_SIZE = 224


def build_student_model() -> nn.Module:
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
    return model


def preprocess_image(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


class ArrayCalibrationReader(CalibrationDataReader):
    def __init__(self, tensors: list[np.ndarray]):
        self.data = iter([{"input": t} for t in tensors])

    def get_next(self):
        return next(self.data, None)


def export_fp32(weights_path: str):
    # Clean up any old external .data file from previous export
    for old in [FP32_ONNX, FP32_ONNX + ".data"]:
        if os.path.exists(old):
            os.remove(old)

    model = build_student_model()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(
        model,
        dummy,
        FP32_ONNX,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,  # Keeps weights inside a single self-contained .onnx file
    )
    print(f"Exported single-file FP32 ONNX -> {FP32_ONNX}")


def quantize_int8(calib_tensors: list[np.ndarray]):
    reader = ArrayCalibrationReader(calib_tensors)
    quantize_static(
        model_input=FP32_ONNX,
        model_output=INT8_ONNX,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
    )
    print(f"Quantized INT8 ONNX -> {INT8_ONNX}")


def benchmark_runtime(onnx_path: str, runs: int = 200) -> dict:
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    dummy = np.random.uniform(-1.0, 1.0, (1, 3, IMG_SIZE, IMG_SIZE)).astype(np.float32)

    for _ in range(25):
        sess.run(None, {"input": dummy})

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": dummy})
        times.append((time.perf_counter() - t0) * 1000)

    return {
        "size_mb": round(size_mb, 2),
        "mean_ms": round(float(np.mean(times)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
    }


def evaluate_val_split(onnx_path: str, df: pd.DataFrame) -> dict:
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    preds = []
    labels = df["Target"].astype(int).tolist()

    for fname in df["filename"]:
        img_path = os.path.join(IMG_DIR, fname)
        logits = sess.run(None, {"input": preprocess_image(img_path)})[0][0]
        preds.append(int(np.argmax(logits)))

    return {
        "accuracy": round(accuracy_score(labels, preds) * 100, 2),
        "f1": round(f1_score(labels, preds), 4),
    }


if __name__ == "__main__":
    export_fp32(WEIGHTS_PATH)

    has_val_data = os.path.exists(VAL_CSV) and os.path.exists(IMG_DIR)
    if has_val_data:
        val_df = pd.read_csv(VAL_CSV)
        calib_tensors = [
            preprocess_image(os.path.join(IMG_DIR, f))
            for f in val_df["filename"].iloc[:64].tolist()
        ]
    else:
        print("Warning: data/val_split.csv not found locally. Using synthetic [-1, 1] tensors for INT8 calibration.")
        rng = np.random.default_rng(42)
        calib_tensors = [
            rng.uniform(-1.0, 1.0, (1, 3, IMG_SIZE, IMG_SIZE)).astype(np.float32)
            for _ in range(64)
        ]

    quantize_int8(calib_tensors)

    fp32_perf = benchmark_runtime(FP32_ONNX)
    int8_perf = benchmark_runtime(INT8_ONNX)
    size_drop = round((1 - int8_perf["size_mb"] / fp32_perf["size_mb"]) * 100, 1)

    print("\n=== NanoRay V2 ONNX Benchmark ===")
    print(f"FP32 -> Size: {fp32_perf['size_mb']} MB | Mean: {fp32_perf['mean_ms']} ms | P95: {fp32_perf['p95_ms']} ms")
    print(f"INT8 -> Size: {int8_perf['size_mb']} MB | Mean: {int8_perf['mean_ms']} ms | P95: {int8_perf['p95_ms']} ms")
    print(f"Size Reduction: {size_drop}%")

    if has_val_data:
        fp32_eval = evaluate_val_split(FP32_ONNX, val_df)
        int8_eval = evaluate_val_split(INT8_ONNX, val_df)
        acc_delta = round(int8_eval["accuracy"] - fp32_eval["accuracy"], 2)
        print(f"FP32 Eval -> Acc: {fp32_eval['accuracy']}% | F1: {fp32_eval['f1']}")
        print(f"INT8 Eval -> Acc: {int8_eval['accuracy']}% | F1: {int8_eval['f1']} ({acc_delta:+.2f}%)")