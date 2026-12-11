import cv2
import time
import torch
import numpy as np
from ultralytics import YOLO

MODEL_PATH = "yolo26n.onnx"
VIDEO_PATH = r"C:\Users\DELL\Documents\Git Projects\bharatpravah\data\blr.mp4"

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open video")

target_classes = {0, 2, 3, 5, 7}

latencies = []
class_counts = {i: 0 for i in target_classes}

frame_count = 0
warmup_frames = 10
max_frames = 200

while frame_count < max_frames:

    ret, frame = cap.read()

    if not ret:
        break

    start = time.perf_counter()

    result = model.predict(
        source=frame,
        imgsz=640,
        conf=0.25,
        device="cpu",
        verbose=False
    )[0]

    elapsed = (time.perf_counter() - start) * 1000

    if frame_count >= warmup_frames:

        latencies.append(elapsed)

        if result.boxes is not None:
            detected_classes = (
                result.boxes.cls.cpu().numpy().astype(int)
            )

            for class_id in detected_classes:
                if class_id in class_counts:
                    class_counts[class_id] += 1

    frame_count += 1

cap.release()

if not latencies:
    raise RuntimeError("No frames were successfully processed")

avg_latency = np.mean(latencies)
avg_fps = 1000 / avg_latency

print("\nYOLO26n CPU Benchmark")
print("----------------------")
print("Frames tested:", len(latencies))
print("Average latency:", round(avg_latency, 2), "ms")
print("Inference FPS:", round(avg_fps, 2))

print("\nClass-wise detections:")

for class_id, count in class_counts.items():
    print(model.names[class_id], ":", count)