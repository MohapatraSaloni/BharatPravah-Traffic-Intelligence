
from __future__ import annotations

from typing import Dict, Any
import time

# -------------------------------------------------
# INITIAL NORMALIZATION SETTINGS
# -------------------------------------------------

PCU_NORMALIZER = 20.0
QUEUE_NORMALIZER = 8.0
PEDESTRIAN_NORMALIZER = 10.0

# Provisional weights for initial experimentation.
# They must be calibrated using traffic observations.

DEMAND_WEIGHTS = {
    "congestion": 0.35,
    "queue": 0.30,
    "pcu": 0.20,
    "pedestrian": 0.00
}

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def calculate_demand_components(metrics: Dict[str, Any]):

    # 1. Congestion score
    congestion = clamp(
        float(metrics.get("congestion_score", 0.0)),
        0.0,
        1.0
    )

    # 2. PCU score
    pcu_count = max(
        0.0,
        float(metrics.get("pcu_count", metrics.get("vehicles", 0.0)))
    )

    pcu_score = clamp(
        pcu_count / PCU_NORMALIZER,
        0.0,
        1.0
    )

    # 3. Queue pressure
    queue_count = metrics.get("queue_vehicle_count")

    if queue_count is not None:

        queue_score = clamp(
            float(queue_count) / QUEUE_NORMALIZER,
            0.0,
            1.0
        )

    else:
        queue_score = None

    # 4. Pedestrian demand
    pedestrians = max(
        0.0,
        float(metrics.get("pedestrians", 0.0))
    )

    pedestrian_score = clamp(
        pedestrians / PEDESTRIAN_NORMALIZER,
        0.0,
        1.0
    )

    # Activate only metrics that are available.
    components = {
        "congestion": congestion,
        "pcu": pcu_score,
        "pedestrian": pedestrian_score
    }

    if queue_score is not None:
        components["queue"] = queue_score

    # Renormalize weights if queue ROI is unavailable.
    active_weight_sum = sum(
        DEMAND_WEIGHTS[key]
        for key in components
    )

    demand_index = sum(
        components[key] * DEMAND_WEIGHTS[key]
        for key in components
    ) / max(active_weight_sum, 1e-9)

    return {
        "congestion_score": round(congestion, 3),
        "pcu_count": round(pcu_count, 2),
        "pcu_score": round(pcu_score, 3),
        "queue_vehicle_count": queue_count,
        "queue_score": (
            round(queue_score, 3)
            if queue_score is not None
            else None
        ),
        "pedestrians": round(pedestrians, 2),
        "pedestrian_score": round(pedestrian_score, 3),
        "demand_index": round(demand_index, 3),
        "active_weights": {
            key: DEMAND_WEIGHTS[key] / active_weight_sum
            for key in components
        }
    }

# -------------------------------------------------
# GREEN-TIME RECOMMENDATION
# -------------------------------------------------

def build_recommendation(
    metrics_payload: Dict[str, Any],
    prev_reco: Dict[str, Any] | None = None,
    cycle_s: int = 90,
    min_green_s: int = 20,
    update_every_s: int = 10,
    smoothing_alpha: float = 0.3
) -> Dict[str, Any]:

    metrics = metrics_payload.get("metrics", {})

    approaches = list(metrics.keys())

    if len(approaches) < 2:

        return {
            "ts": time.time(),
            "status": "insufficient_data",
            "message": "Need at least two approaches."
        }

    # ---------------------------------------------
    # 1. Calculate multi-metric demand
    # ---------------------------------------------

    components = {}
    demand = {}

    for approach in approaches:

        components[approach] = (
            calculate_demand_components(
                metrics[approach]
            )
        )

        # Convert normalized index into 0-100 scale.
        demand[approach] = (
            components[approach]["demand_index"] * 100.0
        )

    total_demand = sum(demand.values())

    # ---------------------------------------------
    # 2. Proportional green-time allocation
    # ---------------------------------------------

    if total_demand <= 1e-9:

        raw_green = {
            key: cycle_s / len(approaches)
            for key in approaches
        }

    else:

        raw_green = {
            key: (
                demand[key] / total_demand
            ) * cycle_s
            for key in approaches
        }

    # ---------------------------------------------
    # 3. Minimum and maximum green constraints
    # ---------------------------------------------

    max_green_s = cycle_s - min_green_s

    constrained = {
        key: clamp(
            raw_green[key],
            min_green_s,
            max_green_s
        )
        for key in approaches
    }

    constrained_total = sum(constrained.values())

    constrained = {
        key: (
            constrained[key] / constrained_total
        ) * cycle_s
        for key in approaches
    }

    # ---------------------------------------------
    # 4. Temporal smoothing
    # ---------------------------------------------

    if prev_reco and prev_reco.get("greens"):

        previous = prev_reco["greens"]

        smoothed = {}

        for key in approaches:

            previous_green = float(
                previous.get(key, constrained[key])
            )

            smoothed[key] = (
                (1.0 - smoothing_alpha) * previous_green
                + smoothing_alpha * constrained[key]
            )

        smoothed_total = sum(smoothed.values())

        greens = {
            key: (
                smoothed[key] / smoothed_total
            ) * cycle_s
            for key in approaches
        }

    else:

        greens = constrained

    # ---------------------------------------------
    # 5. Rounding and cycle correction
    # ---------------------------------------------

    rounded = {
        key: int(round(value))
        for key, value in greens.items()
    }

    difference = cycle_s - sum(rounded.values())

    if difference != 0:

        highest_demand = max(
            demand,
            key=demand.get
        )

        rounded[highest_demand] += difference

    # ---------------------------------------------
    # 6. Human-readable explanation
    # ---------------------------------------------

    highest = max(demand, key=demand.get)

    reason = (
        f"More green allocated to {highest} "
        f"because it has the highest composite "
        f"traffic-demand index."
    )

    return {

        "ts": time.time(),

        "site_id": metrics_payload.get("site_id"),

        "status": "ok",

        "cycle_s": cycle_s,

        "min_green_s": min_green_s,

        "greens": rounded,

        "demand": {
            key: round(value, 2)
            for key, value in demand.items()
        },

        "demand_components": components,

        "reason": reason,

        "updated_every_s": update_every_s

    }