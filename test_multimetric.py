
from backend.metrics import (
    RollingAverager,
    build_metrics_payload
)

from backend.advisor import build_recommendation

rois = {
    "north": (0, 0, 500, 300),
    "south": (0, 300, 500, 600)
}

queue_rois = {
    "north": (100, 200, 400, 290),
    "south": (100, 310, 400, 400)
}

# Example detections for testing only.
detections = [

    {
        "class_name": "car",
        "bbox": [150, 220, 220, 270],
        "confidence": 0.90
    },

    {
        "class_name": "motorcycle",
        "bbox": [250, 220, 290, 260],
        "confidence": 0.85
    },

    {
        "class_name": "bus",
        "bbox": [150, 330, 300, 390],
        "confidence": 0.91
    },

    {
        "class_name": "person",
        "bbox": [350, 100, 390, 180],
        "confidence": 0.87
    }

]

averager = RollingAverager(window_size=10)

payload = build_metrics_payload(
    detections,
    averager=averager,
    rois=rois,
    queue_rois=queue_rois
)

payload["site_id"] = "test"

print("\nTRAFFIC METRICS")

for approach, metrics in payload["metrics"].items():

    print(f"\n{approach.upper()}")

    for key, value in metrics.items():
        print(f"{key}: {value}")

recommendation = build_recommendation(
    metrics_payload=payload,
    cycle_s=90,
    min_green_s=20,
    update_every_s=10
)

print("\nGREEN TIME RECOMMENDATION")
print(recommendation)