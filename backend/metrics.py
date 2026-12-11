
from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from typing import Dict, List, Tuple, Any, Optional
import time


# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

PCU_FACTORS = {
    "car": 1.0,
    "motorcycle": 0.75,
    "bus": 3.7,
    "truck": 3.7,
    "bicycle": 0.5,
}

DEFAULT_KEEP_CLASSES = set(PCU_FACTORS) | {"person"}

DENSITY_THRESHOLD = 0.00012


# -------------------------------------------------
# ROI UTILITIES
# -------------------------------------------------

def roi_area(roi: Tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = roi
    return max(1, (x2 - x1) * (y2 - y1))


def bbox_center(bbox: List[float]):
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def point_in_roi(cx, cy, roi):
    x1, y1, x2, y2 = roi
    return x1 <= cx <= x2 and y1 <= cy <= y2


# -------------------------------------------------
# DETECTION ASSIGNMENT
# -------------------------------------------------

def assign_detections_to_rois(
    detections: List[Dict[str, Any]],
    rois: Dict[str, Tuple[int, int, int, int]],
    keep_classes: set[str] = DEFAULT_KEEP_CLASSES,
    queue_rois: Optional[
        Dict[str, Tuple[int, int, int, int]]
    ] = None,
):

    queue_rois = queue_rois or {}

    counts = {}

    for name in rois:

        counts[name] = {
            "vehicles": 0,
            "pedestrians": 0,
            "class_counts": {
                cls: 0 for cls in PCU_FACTORS
            },
            "queue_vehicles": (
                0 if name in queue_rois else None
            )
        }

    for detection in detections:

        cls = detection.get("class_name", "")

        if cls not in keep_classes:
            continue

        cx, cy = bbox_center(detection["bbox"])

        for approach, roi in rois.items():

            if not point_in_roi(cx, cy, roi):
                continue

            if cls == "person":

                counts[approach]["pedestrians"] += 1

            elif cls in PCU_FACTORS:

                counts[approach]["vehicles"] += 1

                counts[approach]["class_counts"][cls] += 1

                queue_roi = queue_rois.get(approach)

                if (
                    queue_roi is not None
                    and point_in_roi(cx, cy, queue_roi)
                ):
                    counts[approach]["queue_vehicles"] += 1

            break

    return counts


# -------------------------------------------------
# PCU CALCULATION
# -------------------------------------------------

def calculate_pcu(class_counts):

    return sum(
        float(count) * PCU_FACTORS.get(class_name, 0.0)
        for class_name, count in class_counts.items()
    )


# -------------------------------------------------
# METRIC CALCULATION
# -------------------------------------------------

def compute_metrics_from_counts(
    counts,
    rois,
    density_threshold=DENSITY_THRESHOLD
):

    metrics = {}

    for approach, c in counts.items():

        area = roi_area(rois[approach])

        vehicles = float(c["vehicles"])
        pedestrians = float(c["pedestrians"])

        class_counts = c["class_counts"]

        density = vehicles / float(area)

        congestion_score = min(
            1.0,
            density / max(1e-9, density_threshold)
        )

        pcu_count = calculate_pcu(class_counts)

        queue_count = c["queue_vehicles"]

        metrics[approach] = {

            "vehicles": vehicles,

            "pedestrians": pedestrians,

            "class_counts": class_counts,

            "density": density,

            "congestion_score": congestion_score,

            "pcu_count": pcu_count,

            "queue_vehicle_count": queue_count,

            "queue_zone_configured": (
                queue_count is not None
            ),

            "roi_area": float(area)
        }

    return metrics


# -------------------------------------------------
# ROLLING AVERAGER
# -------------------------------------------------

@dataclass
class RollingAverager:

    window_size: int = 10

    def __post_init__(self):

        self.buffers = {}

    def update(self, counts):

        for approach, c in counts.items():

            if approach not in self.buffers:

                self.buffers[approach] = {

                    "pedestrians": deque(
                        maxlen=self.window_size
                    ),

                    "queue_vehicles": deque(
                        maxlen=self.window_size
                    ),

                    "class_counts": {
                        cls: deque(
                            maxlen=self.window_size
                        )
                        for cls in PCU_FACTORS
                    }
                }

            buf = self.buffers[approach]

            buf["pedestrians"].append(
                c["pedestrians"]
            )

            if c["queue_vehicles"] is not None:

                buf["queue_vehicles"].append(
                    c["queue_vehicles"]
                )

            for cls in PCU_FACTORS:

                buf["class_counts"][cls].append(
                    c["class_counts"].get(cls, 0)
                )

    def averaged_counts(self):

        output = {}

        for approach, buf in self.buffers.items():

            class_counts = {

                cls: int(round(
                    sum(values) / max(1, len(values))
                ))

                for cls, values in buf["class_counts"].items()
            }

            vehicles = sum(class_counts.values())

            pedestrian_values = buf["pedestrians"]

            pedestrians = int(round(
                sum(pedestrian_values)
                / max(1, len(pedestrian_values))
            ))

            queue_buffer = buf["queue_vehicles"]

            queue_count = (
                int(round(
                    sum(queue_buffer) / len(queue_buffer)
                ))
                if queue_buffer
                else None
            )

            output[approach] = {

                "vehicles": vehicles,

                "pedestrians": pedestrians,

                "class_counts": class_counts,

                "queue_vehicles": queue_count
            }

        return output


# -------------------------------------------------
# COMPLETE METRICS PAYLOAD
# -------------------------------------------------

def build_metrics_payload(
    detections,
    averager,
    rois,
    density_threshold=DENSITY_THRESHOLD,
    queue_rois=None
):

    # This function now accepts queue_rois.
    counts = assign_detections_to_rois(
        detections,
        rois=rois,
        queue_rois=queue_rois
    )

    averager.update(counts)

    smoothed_counts = averager.averaged_counts()

    metrics = compute_metrics_from_counts(
        smoothed_counts,
        rois=rois,
        density_threshold=density_threshold
    )

    return {

        "ts": time.time(),

        "counts": smoothed_counts,

        "metrics": metrics,

        "density_threshold": density_threshold,

        "rois": {
            key: list(value)
            for key, value in rois.items()
        },

        "queue_rois": {
            key: list(value)
            for key, value in (queue_rois or {}).items()
        }
    }
