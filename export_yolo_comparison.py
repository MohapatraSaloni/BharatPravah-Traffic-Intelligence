
from pathlib import Path
import shutil

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = ROOT / "weights" / "comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


MODELS = [
    ("yolov8n", "yolov8n.pt", None),
    ("yolo11n", "yolo11n.pt", None),
    ("yolo26n", "yolo26n.pt", None),
    ("yolo26n_end2end", "yolo26n.pt", False)
]


for name, weights, nms_setting in MODELS:

    print(f"\nExporting {name}...")

    model = YOLO(weights)

    export_args = {
        "format": "onnx",
        "imgsz": 640,
        "batch": 1,
        "device": "cpu",
        "half": False
    }

    if nms_setting is not None:
        export_args["nms"] = nms_setting

    exported_path = model.export(**export_args)

    exported_path = Path(exported_path)

    destination = OUTPUT_DIR / f"{name}.onnx"

    shutil.copy2(exported_path, destination)

    print("Saved:", destination)


print("\nAll exports completed.")
