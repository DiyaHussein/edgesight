"""
Prometheus metrics for EdgeSight.
"""
from prometheus_client import Histogram, Counter, Gauge

inference_latency = Histogram(
    "edgesight_inference_latency_ms",
    "Inference latency in milliseconds",
    buckets=[1, 5, 10, 15, 20, 30, 50, 100, 200, 500],
)

detection_count = Counter(
    "edgesight_detections_total",
    "Total number of detections",
)

frames_processed = Counter(
    "edgesight_frames_processed_total",
    "Total number of frames processed",
)

model_confidence = Histogram(
    "edgesight_detection_confidence",
    "Detection confidence scores",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

uptime_seconds = Gauge(
    "edgesight_uptime_seconds",
    "Server uptime in seconds",
)
