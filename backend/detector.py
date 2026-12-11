
from pathlib import Path
import threading

from ultralytics import YOLO


# -------------------------------------------------
# PROJECT CONFIGURATION
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_PATH = PROJECT_ROOT / "yolo26n.onnx"

KEEP_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck"
}


class YoloDetector:

    def __init__(
        self,
        model_name=DEFAULT_MODEL_PATH,
        conf=0.35,
        imgsz=640,
        device="cpu"
    ):

        model_path = Path(model_name)

        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path

        if not model_path.exists():
            raise FileNotFoundError(
                f"YOLO model not found: {model_path}"
            )

        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.device = device
        self.model_path = model_path

        # Load YOLO26 ONNX model
        self.model = YOLO(
            str(model_path),
            task="detect"
        )

        # Select only traffic-related classes
        self.keep_ids = [
            int(class_id)
            for class_id, class_name
            in self.model.names.items()
            if class_name.lower() in KEEP_CLASSES
        ]

        if not self.keep_ids:
            raise ValueError(
                "No traffic-related classes found."
            )

        # Protect shared inference across site threads
        self.inference_lock = threading.Lock()

        print("\nYOLO detector initialized")
        print("Model:", self.model_path.name)
        print("Device:", self.device)
        print("Image size:", self.imgsz)
        print("Confidence threshold:", self.conf)

        print(
            "Classes:",
            [self.model.names[i] for i in self.keep_ids]
        )

    def detect(self, frame):

        if frame is None:
            return []

        # Run CPU inference
        with self.inference_lock:

            result = self.model.predict(
                source=frame,
                imgsz=self.imgsz,
                conf=self.conf,
                classes=self.keep_ids,
                device=self.device,
                verbose=False
            )[0]

        detections = []

        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()

        class_ids = (
            result.boxes.cls.cpu()
            .numpy()
            .astype(int)
        )

        for bbox, confidence, class_id in zip(
            boxes,
            scores,
            class_ids
        ):

            x1, y1, x2, y2 = bbox

            detections.append({

                "class_id": int(class_id),

                "class_name": self.model.names[
                    int(class_id)
                ],

                "confidence": float(confidence),

                "bbox": [
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2)
                ]

            })

        return detections

