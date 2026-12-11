from ultralytics import YOLO

model = YOLO("yolo26n.onnx")

print("\nAvailable COCO classes:")

for class_id, class_name in model.names.items():
    print(class_id, ":", class_name)