
from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

VIDEO = ROOT / "data" / "blr.mp4"
MODEL_DIR = ROOT / "weights" / "comparison"
OUT = ROOT / "results" / "visual_comparison"

OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "YOLOv8n": MODEL_DIR / "yolov8n.onnx",
    "YOLO11n": MODEL_DIR / "yolo11n.onnx",
    "YOLO26n": MODEL_DIR / "yolo26n.onnx",
    "YOLO26n_NMS_free": MODEL_DIR / "yolo26n_end2end.onnx"
}

loaded = {
    name: YOLO(str(path), task="detect")
    for name, path in MODELS.items()
}

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Cannot open traffic video")

# Choose 20 different raw-video frame positions.
frame_positions = [
    100, 200, 300, 400, 500,
    600, 700, 800, 900, 1000,
    1100, 1200, 1300, 1400, 1500,
    1600, 1700, 1800, 1900, 2000
]

for position in frame_positions:

    cap.set(cv2.CAP_PROP_POS_FRAMES, position)

    ok, frame = cap.read()

    if not ok:
        continue

    frame = cv2.resize(frame, (960, 540))

    for name, model in loaded.items():

        result = model.predict(
            frame,
            imgsz=640,
            conf=0.35,
            device="cpu",
            verbose=False
        )[0]

        annotated = result.plot()

        save_path = OUT / f"{position}_{name}.jpg"

        cv2.imwrite(str(save_path), annotated)

    print("Saved frame comparison:", position)

cap.release()

print("\nVisual comparison completed:", OUT)