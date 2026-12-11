# BharatPravah
## Computer-Vision-Based Traffic Intelligence and Adaptive Signal-Timing Decision Support

**BharatPravah** is a modular, vision-based traffic monitoring and signal-timing decision-support prototype that converts recorded intersection videos into approach-wise traffic measurements, adaptive green-time recommendations, and short-horizon congestion forecasts.

The system integrates object detection, spatial Region-of-Interest (ROI) mapping, traffic-state estimation, constrained timing allocation, machine-learning-based forecasting, and a FastAPI monitoring interface.

Rather than treating an intersection as a single observation region, BharatPravah spatially associates detected road users with configured approaches, enabling localized traffic analysis and demand estimation.

---

## 1. Problem Statement

Fixed-time traffic signal schedules operate with predetermined green-time allocations, which may not reflect changing traffic demand across intersection approaches.

BharatPravah explores a computer-vision-based alternative in which traffic observations extracted from video are converted into structured approach-level measurements. These measurements are used to generate periodically updated green-time recommendations while a separate forecasting module estimates short-term congestion trends.

The central engineering challenge is to connect the following stages into a coherent pipeline:

- Visual detection of vehicles and other road users.
- Spatial association of detections with individual intersection approaches.
- Estimation of traffic density and congestion.
- Translation of estimated demand into constrained signal-timing recommendations.
- Short-horizon congestion forecasting.
- Visualization and retrieval of system outputs through a monitoring interface.

## 2. System Overview

BharatPravah follows a modular, multi-site processing architecture. Each configured site is associated with a recorded traffic video and its corresponding approach-level ROI definitions.

The application consists of five principal layers:

| Layer | Component | Responsibility |
|---|---|---|
| 1 | Video acquisition | Frame reading, resizing, and buffering |
| 2 | Visual perception | YOLO-based road-user detection |
| 3 | Spatial and traffic analytics | ROI mapping, count aggregation, density, and congestion estimation |
| 4 | Decision and forecasting | Green-time recommendation and independent congestion prediction |
| 5 | Application interface | FastAPI endpoints and web-based monitoring dashboard |

### 2.1 System Architecture

```mermaid
flowchart TB
    subgraph INPUT["1. VIDEO INPUT"]
        A["Configured intersection videos<br/>Bengaluru · Delhi · Kolkata"]
    end

    subgraph VISION["2. VIDEO PROCESSING AND PERCEPTION"]
        B["OpenCV Video Capture"]
        C["Threaded Video Reader<br/>Latest-frame buffer"]
        D["Frame Preprocessing<br/>Resize to 960 × 540"]
        E["YOLOv8n Object Detection<br/>Confidence threshold: 0.35"]
        F["Detection Records<br/>Class · Bounding Box · Confidence"]
        A --> B --> C --> D --> E --> F
    end

    subgraph ANALYTICS["3. SPATIAL TRAFFIC ANALYTICS"]
        G["Bounding-box Centre Extraction"]
        H["Approach-wise ROI Association"]
        I["Vehicle and Person Count Aggregation"]
        J["Rolling Average<br/>10-observation window"]
        K["Traffic Metrics<br/>Density · Congestion Score"]
        F --> G --> H --> I --> J --> K
    end

    subgraph DECISION["4A. SIGNAL-TIMING RECOMMENDATION"]
        L["Basic Demand Estimation<br/>Vehicles + 0.5 × Persons"]
        M["Proportional Green-Time Allocation"]
        N["Timing Constraints<br/>Minimum / Maximum Green"]
        O["Temporal Smoothing<br/>Rounding and Cycle Correction"]
        P["Approach-wise Green-Time<br/>Recommendation"]
        K --> L --> M --> N --> O --> P
    end

    subgraph FORECAST["4B. INDEPENDENT CONGESTION FORECASTING"]
        Q["Historical Traffic Metrics<br/>~60-second input history"]
        R["12-Dimensional Feature Extraction"]
        S["Random Forest Regressor"]
        T["30-Second-Ahead<br/>Congestion Forecast"]
        K --> Q --> R --> S --> T
    end

    subgraph DELIVERY["5. APPLICATION AND OUTPUT"]
        U["FastAPI Service Layer"]
        V["REST API Endpoints"]
        W["Annotated MJPEG Video Stream"]
        X["Web Monitoring Dashboard"]
        P --> U
        T --> U
        F --> U
        K --> U
        U --> V
        U --> W
        V --> X
        W --> X
    end

    classDef input fill:#e9f2ff,stroke:#4776a8,color:#172b4d
    classDef vision fill:#eaf5ee,stroke:#4e8b66,color:#173c25
    classDef analytics fill:#fff4df,stroke:#b58a3b,color:#49330e
    classDef decision fill:#f1eaff,stroke:#8764b0,color:#35224b
    classDef forecast fill:#fcecf2,stroke:#b66b89,color:#542339
    classDef delivery fill:#e8f4f7,stroke:#4d8997,color:#173a43

    class A input
    class B,C,D,E,F vision
    class G,H,I,J,K analytics
    class L,M,N,O,P decision
    class Q,R,S,T forecast
    class U,V,W,X delivery
```

**Architecture note:** The congestion-forecasting branch consumes historical traffic metrics independently of the signal-timing recommendation branch. Forecast predictions are not currently fed into the green-time allocation algorithm.

---

## 3. End-to-End Processing Pipeline

### 3.1 Video Acquisition and Preprocessing

The video acquisition layer uses OpenCV to read recorded MP4 intersection footage. A separate threaded reader maintains a latest-frame buffer so that the processing loop can retrieve frames without waiting for the video-reading operation to complete.

The preprocessing stage:

- Resizes incoming frames to **960 × 540 pixels**.
- Uses a latest-frame buffering strategy.
- Processes every second frame for object detection.
- Updates traffic metrics approximately once per second.
- Replays configured video footage when the end of a clip is reached.

Frame sampling and resizing reduce the computational workload while maintaining a consistent input resolution for subsequent processing.

### 3.2 YOLO-Based Road-User Detection

The visual perception layer uses the **YOLOv8n** object-detection model in the current application runtime.

The detector processes selected frames and generates structured detection outputs containing:

- Class identifier and class name.
- Detection confidence.
- Bounding-box coordinates.

The road-user categories considered by the pipeline are:

| Category | Classes |
|---|---|
| Vehicles | Car, motorcycle, bus, truck, bicycle |
| Person | Person |

The current runtime uses a confidence threshold of **0.35** and processes every second frame.

Detection outputs are passed to the spatial analysis module for approach-level association.

**Tracking limitation:** The current implementation performs frame-level object detection without persistent multi-object tracking. Consequently, observations across successive frames do not represent unique vehicle identities or continuous vehicle trajectories.

### 3.3 Spatial ROI-Based Intersection Analysis

A central design component of BharatPravah is its approach-wise spatial association mechanism.

Instead of aggregating all detections across the entire video frame, the system defines rectangular Regions of Interest (ROIs) corresponding to individual intersection approaches.

For each detected object, the centre of its bounding box is calculated:

\[
x_c=\frac{x_1+x_2}{2},\qquad
y_c=\frac{y_1+y_2}{2}
\]

A detection is assigned to an approach when its centre lies within the corresponding ROI boundaries.

For a rectangular ROI associated with approach \(i\):

\[
R_i=(x_{\min}^{i},y_{\min}^{i},
x_{\max}^{i},y_{\max}^{i})
\]

The assignment rule is:

\[
A(d_j)=
\begin{cases}
i, & (x_c,y_c)\in R_i\\
\varnothing, & \text{otherwise}
\end{cases}
\]

This produces localized observations for each configured approach.

The current demonstration configuration primarily considers two approaches, North and South, with site-specific ROI definitions.

### 3.4 Traffic-State Estimation

The traffic analytics layer converts spatially assigned detections into numerical indicators.

The primary measurements include:

- Approach-wise vehicle count.
- Person-detection count.
- Vehicle density.
- Normalized congestion score.

**Vehicle density**

For approach \(i\), density is calculated as the number of detected vehicles divided by the pixel area of the corresponding ROI:

\[
\rho_i(t)=\frac{N_i(t)}{A_i}
\]

where:

- \(N_i(t)\) represents the vehicle count.
- \(A_i\) represents the ROI area in pixels.

**Normalized congestion score**

The congestion score is computed using the configured density threshold:

\[
C_i(t)=
\min\left(1,\frac{\rho_i(t)}{0.00012}\right)
\]

The resulting score is bounded between 0 and 1.

**Temporal smoothing**

To reduce fluctuations in consecutive detection observations, the traffic analytics module maintains a rolling average over the most recent ten metric observations.

Traffic metrics are refreshed approximately once per second.

The density and congestion values are prototype-specific image-space indicators. They are not calibrated measurements of physical road occupancy or traffic flow.

---

## 4. Adaptive Signal-Timing Recommendation

The recommendation module transforms estimated approach-wise demand into a constrained green-time allocation.

### 4.1 Basic Demand Estimation

The current application uses a basic demand formulation combining vehicle and person-detection counts:

\[
d_i=N_i+\lambda_pP_i
\]

where:

- \(N_i\) is the vehicle count for approach \(i\).
- \(P_i\) is the person-detection count.
- \(\lambda_p=0.5\) is the configured person-weighting factor.

The person-weighting parameter is an experimental configuration value. Person detections are not necessarily equivalent to pedestrians waiting to cross.

### 4.2 Proportional Green-Time Allocation

Let \(T_c\) represent the configured green-time allocation budget. Initial green-time allocation is proportional to estimated demand:

\[
G_i^*=T_c
\frac{d_i}{\sum_{k=1}^{n}d_k}
\]

The current two-approach configuration uses a nominal allocation budget of **90 seconds**.

### 4.3 Timing Constraints

The initial allocation is bounded using configured minimum and maximum green durations:

\[
\tilde{G}_i=
\min\left(
G_{\max},
\max(G_{\min},G_i^*)
\right)
\]

The current configuration uses:

| Parameter | Value |
|---|---:|
| Total allocation budget | 90 seconds |
| Minimum green duration | 20 seconds |
| Maximum green duration | 70 seconds |
| Recommendation update interval | Approximately 10 seconds |
| Smoothing factor | 0.3 |

Following the initial constraints, the allocations are normalized to preserve the total configured budget.

### 4.4 Temporal Smoothing and Cycle Correction

To reduce abrupt changes between consecutive recommendations, the module applies exponential smoothing:

\[
G_i^{(t)}=
(1-\alpha)G_i^{(t-1)}
+\alpha G_i^c
\]

where \(\alpha=0.3\).

The resulting values are normalized, rounded to integer seconds, and corrected for any rounding residual so that the recommended allocations sum to the configured budget.

The final output includes approach-wise green-time values and an explanation of the estimated demand.

**Operational scope:** The recommendation engine produces decision-support outputs for review. It does not transmit timing commands to or actuate a physical traffic-signal controller. The prototype configuration is not a certified intersection signal plan and does not establish controller-level safety or clearance intervals.

---

## 5. Experimental Multi-Metric Traffic-Demand Investigation

In addition to the basic runtime demand formulation, BharatPravah investigates a composite traffic-demand representation intended to capture multiple aspects of intersection conditions.

The experimental formulation combines:

1. Normalized congestion score.
2. Queue-zone detections.
3. PCU-weighted vehicle demand.
4. Person detections.

The composite demand index is:

\[
D_i=
0.35C_i+
0.30Q_i+
0.20V_i+
0.15P_i
\]

where the components are normalized to the range \([0,1]\).

| Component | Interpretation | Experimental normalization |
|---|---|---|
| \(C_i\) | Congestion score | Existing normalized score |
| \(Q_i\) | Queue-zone detections | Queue count divided by 8 and clipped |
| \(V_i\) | PCU-weighted vehicle demand | PCU count divided by 20 and clipped |
| \(P_i\) | Person detections | Person count divided by 10 and clipped |

### 5.1 Passenger Car Equivalent Weighting

The experimental PCU calculation uses class-specific factors:

| Vehicle class | PCU factor |
|---|---:|
| Car | 1.0 |
| Motorcycle | 0.75 |
| Bus | 3.7 |
| Truck | 3.7 |
| Bicycle | 0.5 |

PCU weighting provides a class-sensitive representation of detected vehicle demand.

### 5.2 Validation Status

The composite demand formulation was evaluated using controlled synthetic traffic observations to examine its calculation and resulting allocation behaviour.

It is an experimental extension rather than a claim of complete integration into every site runtime and the monitoring dashboard.

The selected weights and normalization constants are provisional experimental parameters, not standard traffic-engineering values. Queue-zone detections indicate objects within a configured region and should not be interpreted as a directly measured physical queue length.

The relationship between overall vehicle count, PCU demand, and queue-zone count also requires further analysis to avoid double-counting correlated indicators.

---

## 6. Independent Machine-Learning-Based Congestion Forecasting

BharatPravah includes a separate short-horizon congestion-forecasting module based on a **Random Forest Regressor**.

Unlike the signal-timing recommendation module, which uses current traffic observations, the forecasting component uses historical traffic metrics to estimate congestion over a future time window.

### 6.1 Forecasting Workflow

```mermaid
flowchart TD
    A["Historical Traffic Metrics"] --> B["Recent ~60-second History"]
    B --> C["Feature Extraction"]
    C --> D["12-Dimensional Feature Vector"]
    D --> E["Random Forest Regressor"]
    E --> F["Prediction Clipping"]
    F --> G["30-Second-Ahead Congestion Forecast"]
    G --> H["FastAPI Forecast Endpoint"]
    H --> I["Dashboard Visualization"]
```

### 6.2 Feature Engineering

The forecasting implementation uses a 12-dimensional feature vector covering the two configured approaches.

The feature groups comprise:

- Current congestion score.
- Rolling mean congestion score.
- Rolling mean vehicle count.
- Rolling maximum vehicle count.
- Congestion-score trend.
- Vehicle-count trend.

The features are constructed for both approaches using recent traffic history.

### 6.3 Model Configuration

| Parameter | Configuration |
|---|---|
| Model | RandomForestRegressor |
| Number of estimators | 200 |
| Maximum tree depth | 12 |
| Random state | 42 |
| Historical input | Approximately 60 seconds |
| Prediction horizon | 30 seconds |
| Output range | [0, 1] |

The model generates an approach-wise congestion estimate for the subsequent 30-second horizon. Predictions are clipped to the interval \([0,1]\) before being returned by the forecasting service.

The model requires sufficient traffic history and an available trained model file. The backend handles unavailable-model and insufficient-history conditions separately from the main vision pipeline.

**Forecasting evaluation limitation:** The training implementation uses a random train-test split despite constructing samples from overlapping time windows. Temporally related samples may therefore appear in both subsets. A chronological split is required before making reliable claims about forecasting generalization. Held-out MAE and RMSE values are not currently reported.

---

## 7. Backend and Application Interface

The application backend is built using **FastAPI**, which exposes system outputs through HTTP endpoints.

The backend initializes the configured site runtimes and provides access to detection results, traffic metrics, timing recommendations, video streams, and forecasting outputs.

### 7.1 API Endpoints

All site-specific endpoints accept a `site_id` query parameter.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Backend status and configured sites |
| GET | `/detections?site_id=blr` | Latest object detections |
| GET | `/metrics?site_id=blr` | Latest approach-wise traffic metrics |
| GET | `/recommendation?site_id=blr` | Green-time recommendation and demand information |
| GET | `/ml/predict?site_id=blr` | 30-second congestion forecast |
| GET | `/stream/detect?site_id=blr` | Annotated MJPEG video stream |
| GET | `/ui` | Browser-based monitoring dashboard |
| GET | `/docs` | Interactive FastAPI API documentation |

### 7.2 Dashboard Capabilities

The web dashboard provides a consolidated view of the monitoring pipeline.

Its primary capabilities include:

- Configured site selection.
- Annotated traffic-video visualization.
- Vehicle and person-detection information.
- Approach-wise traffic metrics.
- Congestion-score visualization.
- Green-time recommendations.
- Recommendation explanations.
- Short-horizon congestion forecasts when the model and sufficient history are available.

The dashboard receives data through the FastAPI service layer, keeping the processing modules separate from the presentation layer.

---

## 8. Experimental Evaluation

BharatPravah includes a separate CPU-based ONNX inference benchmark to compare the runtime characteristics of lightweight YOLO model variants.

The benchmark used:

- 190 measured frames.
- Input resolution of 640 pixels.
- Confidence threshold of 0.25.
- CPU-based ONNX inference.

### 8.1 Detector Inference Benchmark

| Detector | Mean latency (ms) | Median latency (ms) | P95 latency (ms) | Throughput (FPS) |
|---|---:|---:|---:|---:|
| YOLOv8n | 73.91 | 73.88 | 86.73 | 13.53 |
| YOLO11n | 66.58 | 66.15 | 81.51 | 15.02 |
| YOLO26n Standard | **55.71** | 55.92 | 63.60 | **17.95** |
| YOLO26n NMS-free | 56.31 | 57.37 | 67.81 | 17.76 |

YOLO26n Standard achieved the lowest mean inference latency in this benchmark, at **55.71 ms**, corresponding to approximately **17.95 FPS**.

This benchmark is a separate model-comparison experiment. The current application runtime continues to use YOLOv8n with a confidence threshold of 0.35. The benchmark does not indicate that YOLO26n has replaced the deployed runtime detector.

Inference latency and throughput measure computational performance, not detection accuracy. The available benchmark does not establish comparative precision, recall, or mAP.

### 8.2 Evaluation Scope

The current evaluation covers:

- CPU inference latency and throughput comparison.
- Functional execution of the video-to-detection pipeline.
- Approach-wise ROI association and traffic-metric calculation.
- Synthetic testing of the experimental multi-metric demand formulation.
- Backend endpoint and dashboard functionality.

Real-world traffic-delay reduction, detector accuracy on a labelled test set, and forecasting generalization have not been established through the available quantitative evaluation.

---

## 9. Technology Stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| Video processing | OpenCV |
| Object detection | Ultralytics YOLO |
| Machine learning | Scikit-learn |
| Numerical processing | NumPy |
| Data processing | Pandas |
| Backend framework | FastAPI |
| API server | Uvicorn |
| Model inference benchmarking | ONNX Runtime |

---

## 10. Repository Structure

The principal source modules are organized by responsibility.

```text
BharatPravah-Traffic-Intelligence/
│
├── backend/
│   ├── main.py                  # FastAPI application and API routes
│   ├── vision_runtime.py        # Per-site video and vision pipeline
│   ├── video_stream.py          # Threaded frame acquisition
│   ├── detector.py              # YOLO detection wrapper
│   ├── metrics.py               # ROI mapping and traffic metrics
│   ├── advisor.py               # Green-time recommendation logic
│   ├── site_config.py           # Site and ROI configuration
│   ├── ml_features.py           # Forecasting feature extraction
│   └── ml_layer.py              # Congestion forecasting interface
│
├── ml/
│   ├── train_forecaster.py      # Random Forest training
│   └── eval.py                  # Forecasting / evaluation utilities
│
├── tools/
│   └── roi_picker.py            # ROI selection and configuration utility
│
├── data/                        # Local traffic-video inputs
├── models/                      # Trained model artifacts
│
├── requirements.txt
├── .gitignore
└── README.md
```

The `data/` and `models/` directories may contain local inputs or generated artifacts that are not committed to the repository. The actual project tree may include additional supporting files.

---

## 11. Installation and Execution

### 11.1 Clone the Repository

```bash
git clone https://github.com/MohapatraSaloni/BharatPravah-Traffic-Intelligence.git

cd BharatPravah-Traffic-Intelligence
```

### 11.2 Create a Virtual Environment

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

### 11.3 Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 11.4 Configure Input Videos and Models

Before starting the application:

1. Review `backend/site_config.py`.
2. Check the configured video paths for each site.
3. Place the corresponding recorded video files at those locations.
4. Verify that the YOLOv8n model weights are available to the detector.
5. Place the trained forecasting artifact at the configured path `models/forecaster.pkl` if forecasting output is required.

Video files and model artifacts may be excluded from GitHub because of their size. They must still be available locally at the paths expected by the application.

### 11.5 Start the Backend

From the repository root:

```bash
python -m uvicorn backend.main:app --reload
```

The local application is available at:

| Interface | URL |
|---|---|
| Dashboard | http://127.0.0.1:8000/ui |
| API documentation | http://127.0.0.1:8000/docs |
| Backend status | http://127.0.0.1:8000/ |

### 11.6 Query Individual Components

Example requests:

```bash
curl "http://127.0.0.1:8000/metrics?site_id=blr"
```

```bash
curl "http://127.0.0.1:8000/recommendation?site_id=blr"
```

```bash
curl "http://127.0.0.1:8000/ml/predict?site_id=blr"
```

The configured site identifiers should be checked in `backend/site_config.py`. The `blr` identifier is used here as an example.

---

## 12. Design Considerations and Limitations

BharatPravah is an experimental engineering prototype focused on integrating visual traffic observations with traffic-state analysis and signal-timing decision support.

The following limitations define its current scope:

1. **Recorded-video input:** The demonstrated pipeline processes configured recorded traffic videos. It has not been established as a production live-CCTV deployment.
2. **Frame-level detection:** Persistent tracking and unique vehicle identification are not implemented in the current perception pipeline.
3. **ROI dependency:** Approach-wise measurements depend on manually configured, site-specific ROI coordinates. These require calibration and visual validation for each camera view.
4. **Image-space metrics:** Density and congestion scores are derived from detection counts and ROI pixel areas; they are not calibrated physical traffic-flow measurements.
5. **Timing safety:** The green-time recommendation mechanism is a prototype allocation heuristic. It does not model the complete set of traffic-signal safety requirements, clearance intervals, or controller constraints.
6. **No physical actuation:** Recommendations are displayed for decision support and are not transmitted to physical traffic controllers.
7. **Experimental multi-metric formulation:** The PCU, queue-zone, and composite demand investigation has been evaluated separately and is not established as fully integrated throughout the application runtime.
8. **Forecasting validation:** The forecasting component requires chronological validation on representative time-series observations before predictive performance can be quantified.
9. **Field impact:** Real-world reductions in waiting time, congestion, fuel consumption, or emissions have not been established through field deployment.

These limitations are important for interpreting the experimental results and identifying the next stages of development.

---

## 13. Future Work

Potential extensions to BharatPravah include:

- Validate approach and queue-zone ROIs using representative intersection footage.
- Introduce persistent multi-object tracking for trajectory-level traffic analysis.
- Evaluate detector precision, recall, and mAP using a labelled traffic dataset.
- Improve traffic-demand estimation through controlled component ablation.
- Conduct chronological evaluation of congestion forecasting using MAE and RMSE.
- Integrate and validate the experimental multi-metric demand formulation within the complete runtime.
- Compare timing recommendations against fixed-time and alternative adaptive strategies.
- Perform simulation-based evaluation of traffic dynamics and safety constraints.
- Investigate integration with live camera streams and certified traffic-signal controllers.
- Conduct supervised field validation before any operational deployment.

---

## 14. Project Contribution

BharatPravah demonstrates an integrated engineering workflow connecting computer vision, spatial traffic analysis, decision-support logic, machine learning, backend API development, and dashboard visualization.

The project focuses on translating object-level visual detections into interpretable approach-wise traffic information and using those measurements to support signal-timing decisions.

Its primary contribution is the integration of these components into a modular, configurable prototype, together with separate experimentation on detector inference efficiency and multi-metric demand estimation.

---

## 15. Acknowledgement

Developed as an academic and engineering prototype exploring computer-vision-based traffic intelligence and adaptive signal-timing decision support.

---

**BharatPravah — Translating visual traffic observations into structured traffic intelligence and adaptive timing recommendations.**
