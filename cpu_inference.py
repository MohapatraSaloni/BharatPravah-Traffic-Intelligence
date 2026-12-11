import cv2
import time
from ultralytics import YOLO

# Load ONNX model
model = YOLO("yolo26n.onnx")

VIDEO_PATH = r"C:\Users\DELL\Documents\Git Projects\bharatpravah\data\blr.mp4"

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Cannot open traffic video")

frame_count = 0
start_time = time.perf_counter()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # CPU inference
    results = model.predict(
        source=frame,
        imgsz=640,
        conf=0.25,
        device="cpu",
        verbose=False
    )

    # Draw bounding boxes
    annotated_frame = results[0].plot()

    cv2.imshow(
        "BharatPravah - YOLO26n",
        annotated_frame
    )

    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

elapsed = time.perf_counter() - start_time

print("Frames processed:", frame_count)
print("Total time:", round(elapsed, 2), "seconds")
print("Average processing FPS:", round(frame_count / elapsed, 2))