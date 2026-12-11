BharatPravah

Computer-Vision-Based Traffic Intelligence and Adaptive Signal-Timing Decision Support

BharatPravah is a computer-vision-based traffic monitoring and decision-support prototype that analyses recorded intersection videos, estimates traffic conditions across individual approaches, recommends adaptive green-time allocations, and forecasts short-term congestion.

The project combines object detection, spatial region-of-interest (ROI) analysis, traffic metrics, constrained signal-timing logic, and machine-learning-based congestion forecasting in a unified monitoring application.

Project Overview

Conventional fixed-time traffic signals allocate green time according to predetermined schedules, without directly accounting for changing traffic demand. BharatPravah explores a vision-based approach to monitoring traffic conditions and generating approach-wise timing recommendations.

The system processes recorded traffic videos and transforms object detections into localized traffic measurements. These measurements support traffic-state monitoring and green-time recommendations, while a separate forecasting module estimates congestion 30 seconds ahead.

Key Capabilities

Vehicle and road-user detection: YOLO-based detection and classification on video frames.

Spatial traffic analysis: Bounding-box-centre association with configured ROIs to estimate traffic conditions for individual intersection approaches.

Traffic metrics: Approach-wise vehicle counts, density and congestion estimates, with localized queue-zone detection.

Adaptive timing recommendations: Constrained green-time allocation based on estimated traffic demand.

Congestion forecasting: A Random Forest regression model that predicts short-term congestion from historical traffic features.

Monitoring interface: FastAPI-backed application with an annotated video stream, traffic metrics, recommendations and forecast outputs.

System Architecture

flowchart TD
    A[Recorded Traffic Video] --> B[OpenCV Video Capture]
    B --> C[Frame Buffer and Preprocessing]
    C --> D[YOLO Object Detection]
    D --> E[Bounding-Box Centre Extraction]
    E --> F[Spatial ROI Association]
    F --> G[Approach-wise Traffic Metrics]
    G --> H[Temporal Smoothing]
    H --> I[Green-Time Recommendation]
    H --> J[Historical Metrics]
    J --> K[Feature Extraction]
    K --> L[Random Forest Forecaster]
    I --> M[FastAPI Monitoring Interface]
    L --> M
    D --> M

The forecasting branch is independent of the green-time recommendation module. Forecast outputs are displayed for monitoring and are not used as inputs to the current timing-allocation logic.

Processing Pipeline

Video ingestion: Recorded intersection footage is read using OpenCV.

Frame processing: Frames are resized and passed through the detection pipeline.

Object detection: The configured YOLO detector identifies road users and returns class labels, confidence scores and bounding boxes.

Spatial association: Detection centres are mapped to predefined approach ROIs.

Traffic-state estimation: Detection counts and ROI geometry are used to derive approach-wise traffic metrics. A temporal smoothing window reduces short-term fluctuations.

Timing recommendation: The advisor allocates green time across approaches subject to configured cycle and timing constraints.

Congestion forecasting: Historical traffic measurements are transformed into model features and passed to a Random Forest regressor for a 30-second-ahead congestion estimate.

Visualization: The monitoring interface presents the annotated video stream, traffic metrics, timing recommendations and forecast information.

Experimental Benchmarking

A separate CPU-based ONNX inference benchmark compared four lightweight detector variants. The benchmark used 190 measured frames, a 640-pixel input size and a confidence threshold of 0.25.

Detector

Mean latency (ms)

Throughput (FPS)

YOLOv8n

73.91

13.53

YOLO11n

66.58

15.02

YOLO26n

55.71

17.95

YOLO26n NMS-free

56.31

17.76

YOLO26n standard achieved the lowest mean latency in this benchmark. These figures represent a separate model-comparison experiment; they should not be interpreted as the performance of the detector currently configured in the application runtime. The runtime configuration uses YOLOv8n.

Detection counts from this benchmark are not ground-truth accuracy measurements. A labelled evaluation dataset is required to establish detection precision, recall and mAP.

Experimental Multi-Metric Investigation

An additional controlled synthetic experiment explored combining normalized congestion, PCU-weighted vehicle demand, queue-zone detections and person detections for approach-wise demand estimation.

This investigation is intended to study the behaviour of alternative demand formulations. Its synthetic results are not evidence of real-world traffic improvement or a validated field-level signal-control policy.

Technology Stack

Programming: Python

Computer Vision: OpenCV, YOLO

Machine Learning: Scikit-learn, Random Forest

Backend: FastAPI

Data Processing: NumPy, Pandas

Inference Benchmarking: ONNX Runtime

Configured Demonstration Sites

The project includes site configurations for:

Bengaluru

Delhi

Kolkata

These configurations support the demonstration pipeline using the corresponding recorded video inputs and ROI definitions.

Project Scope and Limitations

BharatPravah is an experimental decision-support prototype, not a production traffic-control deployment.

The current demonstration processes recorded videos rather than production live CCTV feeds.

Green-time outputs are recommendations; the system does not actuate physical traffic signals.

Detector performance comparisons are based on inference benchmarks, not a ground-truth-labelled accuracy evaluation.

The congestion forecasting module is independent of the current green-time allocation logic.

Synthetic multi-metric experiments require further validation using real traffic observations.

Field deployment, simulation-based safety assessment and operational impact evaluation remain future work.

Future Work

Validate and recalibrate spatial ROIs using representative intersection footage.

Evaluate object detection using a labelled traffic dataset.

Improve forecasting validation using chronological train-test splits.

Conduct ablation studies for traffic-demand indicators and timing-allocation strategies.

Evaluate recommendations in a traffic simulation environment.

Investigate integration with live video feeds and supervised field testing.
