
from pathlib import Path
import cv2
import csv

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

VIDEO_PATH = ROOT / "data" / "blr.mp4"
MODEL_DIR = ROOT / "weights" / "comparison"
OUTPUT_DIR = ROOT / "results" / "temporal"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "YOLOv8n": MODEL_DIR / "yolov8n.onnx",
    "YOLO11n": MODEL_DIR / "yolo11n.onnx",
    "YOLO26n": MODEL_DIR / "yolo26n.onnx",
    "YOLO26n_NMS_free": MODEL_DIR / "yolo26n_end2end.onnx"
}

TARGET_NAMES = {
    "person", "bicycle", "car",
    "motorcycle", "bus", "truck"
}

SAMPLE_COUNT = 30
SAMPLE_INTERVAL = 3

rows = []

for model_name, model_path in MODELS.items():

    print("Loading:", model_name)

    model = YOLO(str(model_path), task="detect")

    class_ids = [
        int(i)
        for i, name in model.names.items()
        if name.lower() in TARGET_NAMES
    ]

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {VIDEO_PATH}")

    for sample_index in range(SAMPLE_COUNT):

        frame_index = (
            100 + sample_index * SAMPLE_INTERVAL
        )

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

        ok, frame = cap.read()

        if not ok:
            continue

        frame = cv2.resize(frame, (960, 540))

        result = model.predict(
            frame,
            imgsz=640,
            conf=0.35,
            classes=class_ids,
            device="cpu",
            verbose=False
        )[0]

        counts = {
            name: 0 for name in TARGET_NAMES
        }

        if result.boxes is not None:

            for class_id in (
                result.boxes.cls.cpu()
                .numpy()
                .astype(int)
            ):

                class_name = model.names[
                    int(class_id)
                ]

                counts[class_name] += 1

        row = {
            "model": model_name,
            "frame": frame_index,
            **counts,
            "total": sum(counts.values())
        }

        rows.append(row)

        if sample_index < 5:
            annotated = result.plot()

            cv2.imwrite(
                str(
                    OUTPUT_DIR
                    / f"{model_name}_{frame_index}.jpg"
                ),
                annotated
            )

    cap.release()


csv_path = OUTPUT_DIR / "temporal_detection_counts.csv"

if rows:
    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

print("\nTemporal comparison saved:", csv_path)
