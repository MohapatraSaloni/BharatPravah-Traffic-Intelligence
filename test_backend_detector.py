import cv2

from backend.detector import YoloDetector
from backend.site_config import SITES


# Initialise YOLO26n
detector = YoloDetector(
    model_name="yolo26n.onnx",
    conf=0.35,
    imgsz=640,
    device="cpu"
)

# Select Bengaluru video
video_path = SITES["blr"]["video_path"]

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError(
        f"Cannot open video: {video_path}"
    )

ret, frame = cap.read()

cap.release()

if not ret:
    raise RuntimeError("Cannot read video frame")

# Match application frame resolution
frame = cv2.resize(frame, (960, 540))

# Perform detection
detections = detector.detect(frame)

print("\nYOLO26n Backend Test")
print("---------------------")
print("Total detections:", len(detections))

for detection in detections:
    print(detection)

# Draw output
for detection in detections:

    x1, y1, x2, y2 = map(
        int,
        detection["bbox"]
    )

    label = (
        f'{detection["class_name"]} '
        f'{detection["confidence"]:.2f}'
    )

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2
    )

cv2.imwrite(
    "yolo26_backend_test.jpg",
    frame
)

print("\nOutput saved: yolo26_backend_test.jpg")