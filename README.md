# BharatPravah
## Computer-Vision-Based Traffic Intelligence and Adaptive Signal-Timing Decision Support

BharatPravah is a computer-vision-based traffic monitoring and signal-timing decision-support prototype that transforms recorded intersection videos into structured, approach-wise traffic observations.

The system integrates YOLO-based road-user detection, spatial Region-of-Interest (ROI) analysis, traffic-state estimation, constrained green-time recommendation, and machine-learning-based congestion forecasting. A FastAPI backend exposes these outputs through a web-based monitoring dashboard.

The central design principle is to move beyond intersection-wide vehicle counting and associate detected road users with individual approaches, enabling localized traffic analysis and demand-based timing recommendations.

---

## 1. Project Overview

### Problem

Fixed-time traffic signals use predetermined green-time allocations, which may not reflect changing traffic demand across intersection approaches.

BharatPravah explores a vision-based decision-support approach in which video observations are converted into approach-level traffic measurements. These measurements are used to estimate congestion and recommend green-time allocations within configured timing constraints.

A separate forecasting module estimates short-horizon congestion using historical traffic metrics.

### System Objectives

- Detect vehicles and other road users from recorded intersection videos.
- Associate detections with individual approaches using spatial ROI mapping.
- Estimate approach-wise vehicle counts, density, and congestion.
- Generate periodically updated green-time recommendations.
- Forecast congestion approximately 30 seconds ahead using a Random Forest model.
- Expose detection, analytics, recommendations, and forecasts through a FastAPI monitoring interface.

### Key Capabilities

| Component | Capability |
|---|---|
| Computer vision | YOLO-based vehicle and person detection |
| Spatial analysis | Bounding-box-centre-based approach association |
| Traffic analytics | Vehicle counts, density, and normalized congestion |
| Decision support | Constrained, smoothed green-time recommendations |
| Forecasting | Independent 30-second congestion prediction |
| Application layer | FastAPI endpoints and browser-based dashboard |
| Benchmarking | CPU ONNX inference comparison of lightweight YOLO variants |

---

## 2. System Architecture

BharatPravah follows a modular, multi-site processing architecture. Each configured site has its own recorded video input and site-specific ROI definitions.

The architecture separates visual perception, spatial traffic analytics, timing recommendation, forecasting, and application delivery.

### 2.1 End-to-End Processing Architecture

```mermaid
flowchart TB
    A["RECORDED INTERSECTION VIDEO<br/>Bengaluru / Delhi / Kolkata"]
    B["VIDEO ACQUISITION<br/>OpenCV VideoCapture"]
    C["FRAME BUFFERING<br/>Threaded latest-frame reader"]
    D["FRAME PREPROCESSING<br/>Resize to 960 x 540<br/>Process every second frame"]
    E["OBJECT DETECTION<br/>YOLOv8n<br/>Confidence threshold: 0.35"]
    F["DETECTION OUTPUT<br/>Class, confidence, bounding box"]
    G["SPATIAL ASSOCIATION<br/>Bounding-box centre extraction<br/>Approach-wise ROI mapping"]
    H["TRAFFIC-STATE ESTIMATION<br/>Count aggregation and temporal averaging<br/>Density and congestion calculation"]
    I["FASTAPI SERVICE LAYER<br/>Detection, metrics, recommendation and forecast APIs"]
    J["WEB MONITORING DASHBOARD<br/>Annotated video and analytical outputs"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
```

The processing pipeline converts object-level detections into structured traffic measurements. These measurements are then consumed by the recommendation and forecasting modules.

### 2.2 Application Modules

| Module | Main responsibility |
|---|---|
| `video_stream.py` | Threaded video reading and latest-frame buffering |
| `detector.py` | YOLO-based object detection |
| `vision_runtime.py` | Per-site video and perception processing |
| `metrics.py` | Spatial ROI association and traffic metrics |
| `advisor.py` | Green-time recommendation logic |
| `site_config.py` | Site-specific video and ROI configuration |
| `ml_features.py` | Historical feature extraction |
| `ml_layer.py` | Random Forest forecasting interface |
| `main.py` | FastAPI application, endpoint routing, and dashboard delivery |

---

## 3. Video Acquisition and Visual Perception

### 3.1 Video Acquisition and Preprocessing

The acquisition layer uses OpenCV to read configured recorded MP4 videos.

A threaded video reader maintains a latest-frame buffer, allowing the processing loop to retrieve the most recent available frame without waiting for the video-reading operation to complete.

The preprocessing stage:

- Resizes frames to a fixed resolution of **960 x 540 pixels**.
- Uses a latest-frame buffering strategy.
- Performs object detection on every second frame.
- Updates traffic metrics approximately once per second.
- Replays configured video footage when the end of a clip is reached.

Frame sampling and resizing reduce the computational workload while maintaining a consistent image size for the perception pipeline.

### 3.2 YOLO-Based Road-User Detection

The current application runtime uses the **YOLOv8n** object-detection model.

The detector processes selected frames and produces structured outputs containing:

- Class identifier and class name.
- Detection confidence.
- Bounding-box coordinates.

The considered road-user classes are:

| Category | Classes |
|---|---|
| Vehicles | Car, motorcycle, bus, truck, bicycle |
| Person | Person |

The current runtime configuration uses:

| Parameter | Value |
|---|---:|
| Detector | YOLOv8n |
| Confidence threshold | 0.35 |
| Detection interval | Every 2nd frame |
| Processing resolution | 960 x 540 |

The detection output is represented as a set of object-level observations:

```text
Detection = {
    class_id,
    class_name,
    confidence,
    bbox: [x1, y1, x2, y2]
}
```

**Tracking limitation:** The current perception pipeline performs frame-level object detection without persistent multi-object tracking. Detections across successive frames therefore do not represent unique vehicle identities or continuous vehicle trajectories.

---

## 4. Spatial ROI-Based Traffic Analysis

A central design element of BharatPravah is the spatial association of detected road users with individual intersection approaches.

Instead of aggregating all detected objects across the entire frame, the system uses predefined rectangular Regions of Interest (ROIs) representing the approaches of an intersection.

### 4.1 Bounding-Box Centre Extraction

For a detected object with bounding-box coordinates $(x_1,y_1,x_2,y_2)$, its centre is calculated as:

```math
x_c = \frac{x_1+x_2}{2},
\qquad
y_c = \frac{y_1+y_2}{2}
```

### 4.2 Approach-Wise ROI Association

For approach $i$, define its rectangular ROI as:

```math
R_i =
(x_{\min}^{i},y_{\min}^{i},
x_{\max}^{i},y_{\max}^{i})
```

A detection is associated with an approach when its bounding-box centre lies within that approach's ROI:

```math
A(d_j)=
\begin{cases}
i, & (x_{c,j},y_{c,j})\in R_i \\
\varnothing, & \text{otherwise}
\end{cases}
```

The resulting association provides localized observations for each configured approach.

The current two-approach demonstration primarily considers **North** and **South**, with site-specific ROI coordinates.

### 4.3 Detection Aggregation

Vehicle and person detections are aggregated separately for each approach.

The approach-wise vehicle count is:

```math
N_i(t)=
\sum_{j=1}^{M_t}
\mathbb{1}
\left[
A(d_j)=i
\land
\operatorname{class}(d_j)\in\mathcal{C}_v
\right]
```

The person-detection count is:

```math
P_i(t)=
\sum_{j=1}^{M_t}
\mathbb{1}
\left[
A(d_j)=i
\land
\operatorname{class}(d_j)=\text{person}
\right]
```

Here, $M_t$ is the number of detections in the selected frame and $\mathcal{C}_v$ is the set of vehicle classes.

Each detection is assigned to at most one configured ROI by the current mapping function.

---

## 5. Traffic-State Estimation

The traffic analytics module converts approach-wise detection observations into numerical indicators of traffic conditions.

The primary metrics include:

- Vehicle count.
- Person-detection count.
- Vehicle density.
- Normalized congestion score.

### 5.1 Temporal Averaging

Frame-level detections can fluctuate because of occlusion, intermittent visibility, and detection-confidence variations.

To reduce short-term fluctuations, the system maintains a rolling averaging mechanism over the most recent **10 metric observations**.

This produces a smoothed representation of approach-wise traffic counts before the congestion calculation.

### 5.2 Vehicle Density

For approach $i$, vehicle density is calculated as:

```math
\rho_i(t)=\frac{N_i(t)}{A_i}
```

where:

- $N_i(t)$ is the observed vehicle count.
- $A_i$ is the pixel area of the corresponding ROI.

### 5.3 Normalized Congestion Score

The congestion score is computed using a configured density threshold:

```math
C_i(t)=
\min\left(
1,\frac{\rho_i(t)}{0.00012}
\right)
```

The resulting score lies between 0 and 1.

| Score range | Interpretation |
|---|---|
| Near 0 | Low estimated congestion |
| Intermediate | Moderate estimated congestion |
| Near 1 | High estimated congestion |

These values are prototype-specific image-space indicators. They are not calibrated physical measurements of road occupancy, traffic flow, or queue length.

Metrics are updated approximately once per second.

---

## 6. Adaptive Signal-Timing Recommendation

The recommendation module transforms estimated approach-wise demand into a constrained green-time allocation.

The current application runtime uses a basic vehicle/person-count-based demand formulation.

### 6.1 Basic Demand Estimation

For approach $i$, the basic demand is:

```math
d_i=N_i+\lambda_pP_i
```

where:

- $N_i$ represents the vehicle count.
- $P_i$ represents the person-detection count.
- $\lambda_p=0.5$ is the configured person-weighting factor.

The person-weighting factor is an implementation setting. Person detections should not automatically be interpreted as pedestrians waiting to cross.

### 6.2 Proportional Green-Time Allocation

Let $T_c$ represent the configured green-time allocation budget.

The initial allocation for approach $i$ is proportional to its estimated demand:

```math
G_i^*=
T_c\frac{d_i}{\sum_{k=1}^{n}d_k}
```

The current two-approach configuration uses a nominal allocation budget of **90 seconds**.

### 6.3 Timing Constraints

The initial green-time allocation is bounded using configured minimum and maximum values:

```math
\widetilde{G}_i=
\min\left(
G_{\max},
\max(G_{\min},G_i^*)
\right)
```

The current configuration uses:

| Parameter | Value |
|---|---:|
| Allocation budget | 90 seconds |
| Minimum green | 20 seconds |
| Maximum green | 70 seconds |
| Recommendation update interval | Approximately 10 seconds |
| Smoothing factor | 0.3 |

Following the initial bounds, the allocation is normalized to preserve the total configured budget:

```math
G_i^c=
\frac{\widetilde{G}_i}
{\sum_{k=1}^{n}\widetilde{G}_k}
T_c
```

### 6.4 Temporal Smoothing

To avoid abrupt changes between successive recommendations, exponential smoothing is applied when a previous allocation is available:

```math
G_i^{(t)}=
(1-\alpha)G_i^{(t-1)}
+\alpha G_i^c
```

where $\alpha=0.3$.

The smoothed allocation is normalized, rounded to integer seconds, and corrected for the remaining rounding difference so that the integer recommendations sum to the configured budget.

### 6.5 Signal-Timing Workflow

```mermaid
flowchart TB
    A["APPROACH-WISE TRAFFIC METRICS<br/>Vehicle and person counts"]
    B["BASIC DEMAND ESTIMATION<br/>Vehicles + 0.5 x Persons"]
    C["PROPORTIONAL ALLOCATION<br/>90-second budget"]
    D["TIMING BOUNDING<br/>Minimum: 20 s<br/>Maximum: 70 s"]
    E["BUDGET NORMALIZATION"]
    F["TEMPORAL SMOOTHING<br/>Alpha = 0.3"]
    G["INTEGER ROUNDING<br/>Residual cycle correction"]
    H["FINAL GREEN-TIME RECOMMENDATION<br/>Approach-wise allocation"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
```

The recommendation is refreshed approximately every ten seconds and is exposed through the backend for operator review.

**Operational scope:** The module generates decision-support recommendations. It does not transmit commands to or actuate physical traffic-signal controllers. The configured timing logic is not a certified signal plan and does not establish controller-level safety, clearance intervals, or intersection-specific traffic-engineering suitability.

---

## 7. Experimental Multi-Metric Demand Investigation

In addition to the basic runtime demand formulation, BharatPravah investigates a composite demand representation that combines multiple traffic indicators.

The experimental formulation considers:

1. Normalized congestion score.
2. Queue-zone detections.
3. PCU-weighted vehicle demand.
4. Person detections.

The composite demand index is:

```math
D_i=
0.35C_i+
0.30Q_i+
0.20V_i+
0.15P_i
```

The individual components are normalized to the interval $[0,1]$.

| Component | Description | Experimental normalization |
|---|---|---|
| $C_i$ | Congestion score | Existing normalized congestion value |
| $Q_i$ | Queue-zone detections | Queue count / 8, clipped to 1 |
| $V_i$ | PCU-weighted vehicle demand | PCU count / 20, clipped to 1 |
| $P_i$ | Person detections | Person count / 10, clipped to 1 |

### 7.1 PCU-Weighted Vehicle Demand

The experimental PCU calculation uses class-specific factors:

| Vehicle class | PCU factor |
|---|---:|
| Car | 1.0 |
| Motorcycle | 0.75 |
| Bus | 3.7 |
| Truck | 3.7 |
| Bicycle | 0.5 |

The PCU-weighted vehicle demand is calculated by summing the corresponding class weights over the detected vehicles.

### 7.2 Queue-Zone Analysis

A localized queue-zone ROI can be used to count detections whose bounding-box centres fall within the configured queue region.

This provides an additional spatial indicator of traffic concentration near an approach.

It does not measure physical queue length, vehicle stopping duration, or stationary-vehicle status.

### 7.3 Experimental Status and Limitations

The composite demand calculation was evaluated using controlled synthetic traffic observations to verify its computation and resulting allocation behaviour.

It is an experimental extension and is **not established as fully integrated into every site runtime and the monitoring dashboard**.

The selected weights and normalization constants are provisional experimental settings, not established traffic-engineering standards.

Furthermore:

- Congestion and PCU demand both depend on vehicle observations.
- Queue-zone detections form a subset of broader approach observations.
- Person detections may include motorcycle riders and are not necessarily equivalent to crossing demand.

These correlations require further ablation and validation to avoid double-counting related traffic indicators.

---

## 8. Independent Congestion Forecasting

BharatPravah includes a separate machine-learning module for short-horizon congestion forecasting using a **Random Forest Regressor**.

Unlike the signal-timing recommendation module, which uses current traffic-demand measurements, the forecasting branch processes historical traffic metrics to predict subsequent congestion.

### 8.1 Forecasting Workflow

```mermaid
flowchart TB
    A["HISTORICAL TRAFFIC METRICS"]
    B["RECENT HISTORY<br/>Approximately 60 seconds"]
    C["FEATURE EXTRACTION<br/>12-dimensional feature vector"]
    D["RANDOM FOREST REGRESSOR<br/>200 estimators<br/>Maximum depth: 12"]
    E["PREDICTION CLIPPING<br/>Range: 0 to 1"]
    F["CONGESTION FORECAST<br/>30-second prediction horizon"]
    G["FASTAPI FORECAST ENDPOINT"]
    H["DASHBOARD VISUALIZATION"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
```

### 8.2 Feature Engineering

The forecasting implementation constructs a 12-dimensional feature vector across the two configured approaches.

The feature groups include:

| Feature group | Description |
|---|---|
| Current congestion | Latest congestion score |
| Mean congestion | Rolling mean over recent observations |
| Mean vehicle count | Rolling mean of vehicle counts |
| Maximum vehicle count | Rolling maximum of vehicle counts |
| Congestion trend | Recent change in congestion score |
| Vehicle-count trend | Recent change in vehicle count |

Each feature group contains one value per approach.

### 8.3 Model Configuration

| Parameter | Configuration |
|---|---|
| Model | RandomForestRegressor |
| Number of trees | 200 |
| Maximum depth | 12 |
| Random state | 42 |
| Historical lookback | 60 seconds |
| Forecast horizon | 30 seconds |
| Prediction range | [0, 1] |

The prediction target represents the average congestion score over the subsequent 30-second horizon rather than a single future instant.

Predictions are clipped to the range $[0,1]$ before being returned by the forecasting service.

The model requires sufficient historical observations and an available trained model artifact.

### 8.4 Forecasting Evaluation Limitation

The training implementation uses a random 80:20 train-test split despite constructing samples from overlapping temporal windows. Related observations may therefore appear in both training and test subsets.

A chronological train-test split is required for more reliable assessment of generalization.

Forecasting accuracy has not been established through reported held-out MAE or RMSE measurements.

**Architectural distinction:** The forecasting branch operates independently of the green-time recommendation algorithm. Its predicted congestion values are exposed through a separate backend endpoint and are not currently used to calculate green-time allocations.

---

## 9. Backend and Dashboard Architecture

The application backend is implemented using **FastAPI**.

It initializes the configured site runtimes and provides API access to the outputs of the visual processing, traffic analytics, recommendation, and forecasting modules.

### 9.1 API Endpoints

All site-specific endpoints accept a `site_id` query parameter.

| Method | Endpoint | Responsibility |
|---|---|---|
| GET | `/` | Backend status and configured site identifiers |
| GET | `/detections?site_id=blr` | Latest object-detection results |
| GET | `/metrics?site_id=blr` | Approach-wise traffic metrics |
| GET | `/recommendation?site_id=blr` | Green-time recommendation and demand information |
| GET | `/ml/predict?site_id=blr` | Short-horizon congestion forecast |
| GET | `/stream/detect?site_id=blr` | Annotated MJPEG video stream |
| GET | `/ui` | Web monitoring dashboard |
| GET | `/docs` | Interactive FastAPI API documentation |

### 9.2 Dashboard Functionality

The monitoring interface consolidates outputs from the application modules.

Its main capabilities include:

- Configured site selection.
- Annotated video-stream visualization.
- Vehicle and person-detection information.
- Approach-wise traffic metrics.
- Congestion-score visualization.
- Green-time recommendation display.
- Recommendation explanations.
- Congestion forecast visualization when the model and sufficient history are available.

The dashboard communicates with the FastAPI backend, separating processing logic from application presentation.

---

## 10. Experimental Evaluation and Detector Benchmarking

A separate CPU-based ONNX inference benchmark compared four lightweight YOLO detector variants.

### 10.1 Benchmark Configuration

| Parameter | Setting |
|---|---|
| Execution environment | CPU |
| Inference format | ONNX |
| Number of measured frames | 190 |
| Input resolution | 640 pixels |
| Confidence threshold | 0.25 |
| Performance measures | Mean, median, P95 latency and FPS |

### 10.2 Detector Benchmark Results

| Detector | Mean latency (ms) | Median latency (ms) | P95 latency (ms) | Throughput (FPS) |
|---|---:|---:|---:|---:|
| YOLOv8n | 73.91 | 73.88 | 86.73 | 13.53 |
| YOLO11n | 66.58 | 66.15 | 81.51 | 15.02 |
| YOLO26n Standard | **55.71** | 55.92 | 63.60 | **17.95** |
| YOLO26n NMS-free | 56.31 | 57.37 | 67.81 | 17.76 |

YOLO26n Standard achieved the lowest mean inference latency in this benchmark at **55.71 ms**, corresponding to approximately **17.95 FPS**.

This is a separate model-comparison experiment. The current application runtime still uses YOLOv8n; the benchmark does not establish that YOLO26n has replaced the runtime detector.

The benchmark evaluates computational latency and throughput, not object-detection accuracy. Detection counts alone do not establish precision, recall, or mAP.

### 10.3 Evaluation Scope

The available experimental work covers:

- CPU-based ONNX inference benchmarking.
- Functional execution of the video-to-detection pipeline.
- Approach-wise ROI association and traffic-metric calculation.
- Synthetic validation of the experimental composite-demand calculation.
- Backend endpoint and dashboard functionality.

Real-world traffic-delay reduction, detector accuracy on a labelled test set, and forecasting generalization have not been established through the available quantitative evaluation.

---

## 11. Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Computer vision | OpenCV |
| Object detection | Ultralytics YOLO |
| Machine learning | Scikit-learn |
| Numerical processing | NumPy |
| Data processing | Pandas |
| Backend framework | FastAPI |
| API server | Uvicorn |
| Inference benchmarking | ONNX Runtime |

---

## 12. Repository Structure

The principal source modules are organized by functional responsibility.

```text
BharatPravah-Traffic-Intelligence/
│
├── backend/
│   ├── main.py
│   ├── vision_runtime.py
│   ├── video_stream.py
│   ├── detector.py
│   ├── metrics.py
│   ├── advisor.py
│   ├── site_config.py
│   ├── ml_features.py
│   └── ml_layer.py
│
├── ml/
│   ├── train_forecaster.py
│   └── eval.py
│
├── tools/
│   └── roi_picker.py
│
├── data/
│   └── Recorded traffic-video inputs
│
├── models/
│   └── Trained forecasting artifacts
│
├── requirements.txt
├── .gitignore
└── README.md
```

This tree highlights the core modules; supporting files and local artifacts may also be present in the repository.

---

## 13. Installation and Execution

### 13.1 Clone the Repository

```bash
git clone https://github.com/MohapatraSaloni/BharatPravah-Traffic-Intelligence.git

cd BharatPravah-Traffic-Intelligence
```

### 13.2 Create a Virtual Environment

**Windows PowerShell**

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python -m venv .venv

source .venv/bin/activate
```

### 13.3 Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 13.4 Configure Video Inputs and Model Artifacts

Before starting the application:

1. Review `backend/site_config.py`.
2. Verify the configured video paths for each site.
3. Place the corresponding recorded video files at the expected local paths.
4. Ensure the YOLOv8n weights are available to the detector.
5. Place the trained forecasting artifact at `models/forecaster.pkl` when forecasting output is required.

Large video files and model artifacts may be excluded from GitHub through `.gitignore`. They must still be available locally at the paths expected by the application.

**ROI calibration:** Verify that each configured ROI lies within the resized frame boundaries and corresponds to the intended approach in the actual video.

### 13.5 Start the FastAPI Application

Run from the repository root:

```bash
python -m uvicorn backend.main:app --reload
```

The local application is available at:

| Interface | URL |
|---|---|
| Monitoring dashboard | http://127.0.0.1:8000/ui |
| Interactive API documentation | http://127.0.0.1:8000/docs |
| Backend status | http://127.0.0.1:8000/ |

### 13.6 Query the API

Example metric request:

```bash
curl "http://127.0.0.1:8000/metrics?site_id=blr"
```

Example recommendation request:

```bash
curl "http://127.0.0.1:8000/recommendation?site_id=blr"
```

Example forecasting request:

```bash
curl "http://127.0.0.1:8000/ml/predict?site_id=blr"
```

The example uses the `blr` site identifier. Check `backend/site_config.py` for the identifiers configured in your local environment.

---

## 14. Design Limitations

BharatPravah is an experimental engineering prototype focused on integrating visual traffic observations with traffic-state analytics and signal-timing decision support.

Its current limitations include:

1. **Recorded-video input:** The demonstrated pipeline processes configured MP4 footage; production live-CCTV deployment has not been established.
2. **No persistent tracking:** The perception module does not provide unique vehicle identities or continuous trajectories.
3. **Predefined spatial regions:** ROI-based measurements depend on site-specific configuration and camera-view calibration.
4. **Image-space metrics:** Density and congestion estimates use pixel-based ROI areas and are not calibrated physical traffic-flow measurements.
5. **Prototype timing logic:** The recommendation engine does not implement the complete safety and clearance requirements of a certified intersection controller.
6. **No physical signal actuation:** Timing outputs are recommendations for review, not commands to operational signals.
7. **Experimental multi-metric formulation:** PCU, queue-zone, and composite-demand calculations have been evaluated separately and are not established as fully integrated into the complete application runtime.
8. **Forecasting validation:** The forecasting model requires chronological evaluation against representative time-series observations.
9. **Field-impact validation:** Real-world reductions in waiting time, congestion, fuel consumption, or emissions have not been established through field deployment.

These limitations define the current scope of the prototype and the areas requiring further validation.

---

## 15. Future Work

Potential extensions include:

- Validate and recalibrate approach-level and queue-zone ROIs.
- Introduce persistent multi-object tracking for trajectory-level analysis.
- Evaluate object detection using a labelled traffic dataset.
- Conduct ablation studies for the individual traffic-demand indicators.
- Integrate and validate the experimental multi-metric formulation within the complete application runtime.
- Improve congestion-forecasting validation using chronological splits, MAE, and RMSE.
- Compare timing recommendations against fixed-time and alternative adaptive strategies.
- Conduct simulation-based traffic and safety evaluation.
- Investigate live-camera integration and certified signal-controller interfaces.
- Perform supervised field validation before operational deployment.

---

## 16. Project Contribution

BharatPravah demonstrates an integrated engineering workflow connecting computer vision, spatial traffic analysis, decision-support logic, machine learning, backend API development, and dashboard visualization.

The project focuses on transforming object-level visual detections into interpretable approach-wise traffic information and using these measurements to support signal-timing recommendations.

Its primary contribution is the integration of these components into a modular, configurable prototype, together with separate experimentation on detector inference efficiency and multi-metric traffic-demand estimation.

---

**BharatPravah — Translating visual traffic observations into structured traffic intelligence and adaptive timing recommendations.**
