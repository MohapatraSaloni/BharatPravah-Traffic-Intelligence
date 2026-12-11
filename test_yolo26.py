import cv2
import time
from ultralytics import YOLO

# Load the lightweight YOLO26 model
model = YOLO("yolo26n.pt")

# Export to ONNX for CPU inference
model.export(
    format="onnx",
    imgsz=640,
    half=False
)

print("ONNX export completed!")