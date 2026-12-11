
from pathlib import Path
import time
import csv
import json
import statistics

import cv2
import numpy as np

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent

VIDEO_PATH = ROOT / "data" / "blr.mp4"

MODEL_DIR = ROOT / "weights" / "comparison"

OUTPUT_CSV = ROOT / "results" / "yolo_cpu_comparison.csv"

IMG_SIZE = 640
CONF = 0.35

FRAME_W = 960
FRAME_H = 540

DETECT_EVERY = 2
WARMUP = 10
MEASURED = 190

TARGET_CLASSES = {
    "person", "bicycle", "car",
    "motorcycle", "bus", "truck"
}


def benchmark(model_path, label):

    print(f"\nBenchmarking {label}")

    model = YOLO(str(model_path), task="detect")

    class_ids = [
        int(i)
        for i, name in model.names.items()
        if name.lower() in TARGET_CLASSES
    ]

    if not class_ids:
        raise ValueError("Traffic classes not found")

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    latencies = []

    class_counts = {
        model.names[i]: 0
        for i in class_ids
    }

    raw_frame_index = 0
    prediction_index = 0

    try:
        while prediction_index < WARMUP + MEASURED:

            ret, frame = cap.read()

            if not ret:
                break

            current_index = raw_frame_index
            raw_frame_index += 1

            # Match project frame sampling
            if current_index % DETECT_EVERY != 0:
                continue

            # Match VideoCamera preprocessing
            frame = cv2.resize(
                frame,
                (FRAME_W, FRAME_H)
            )

            start = time.perf_counter()

            result = model.predict(
                source=frame,
                imgsz=IMG_SIZE,
                conf=CONF,
                classes=class_ids,
                device="cpu",
                verbose=False
            )[0]

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            if prediction_index >= WARMUP:

                latencies.append(elapsed_ms)

                if result.boxes is not None:

                    ids = (
                        result.boxes.cls.cpu()
                        .numpy()
                        .astype(int)
                    )

                    for class_id in ids:

                        class_name = model.names[
                            int(class_id)
                        ]

                        class_counts[class_name] += 1

            prediction_index += 1

    finally:
        cap.release()

    if len(latencies) == 0:
        raise RuntimeError("No measured frames")

    if len(latencies) < MEASURED:
        print(
            f"Warning: only {len(latencies)} "
            f"of {MEASURED} frames were measured"
        )

    avg_latency = statistics.mean(latencies)

    return {
        "model": label,
        "frames": len(latencies),
        "avg_latency_ms": round(avg_latency, 2),
        "median_latency_ms": round(
            statistics.median(latencies), 2
        ),
        "p95_latency_ms": round(
            float(np.percentile(latencies, 95)), 2
        ),
        "fps": round(1000 / avg_latency, 2),
        "detection_instances": sum(
            class_counts.values()
        ),
        "class_counts": class_counts
    }


def main():

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(VIDEO_PATH)

    if not MODEL_DIR.exists():
        raise FileNotFoundError(MODEL_DIR)

    model_files = [
        ("YOLOv8n", MODEL_DIR / "yolov8n.onnx"),
        ("YOLO11n", MODEL_DIR / "yolo11n.onnx"),
        ("YOLO26n", MODEL_DIR / "yolo26n.onnx"),
        (
            "YOLO26n-NMS-free",
            MODEL_DIR / "yolo26n_end2end.onnx"
        )
    ]

    results = []

    for label, path in model_files:

        if not path.exists():
            print("Skipping missing model:", path)
            continue

        try:
            output = benchmark(path, label)
            results.append(output)

            print("\n", output)

        except Exception as error:
            print(label, "FAILED:", error)

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fields = [
            "model",
            "frames",
            "avg_latency_ms",
            "median_latency_ms",
            "p95_latency_ms",
            "fps",
            "detection_instances",
            "class_counts"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for result in results:

            row = result.copy()

            row["class_counts"] = json.dumps(
                row["class_counts"]
            )

            writer.writerow(row)

    print("\nComparison saved to:")
    print(OUTPUT_CSV)


if __name__ == "__main__":
    main()
