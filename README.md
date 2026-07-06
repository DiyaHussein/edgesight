# EdgeSight

Real-time edge AI pipeline — YOLOv8 object detection with ONNX quantization, FastAPI serving, and full Grafana monitoring.

## Architecture

```mermaid
graph LR
    A[IP Camera / Image] --> B[FastAPI Server]
    B --> C[ONNX Inference Engine]
    C --> D[NMS Post-Processing]
    B --> E[Prometheus Metrics]
    E --> F[Grafana Dashboard]
    D --> G[JSON Response]
```

## Quickstart

```bash
# 1. Export model (requires ultralytics)
python -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.export(format='onnx', imgsz=640, simplify=True)
import shutil, os
os.makedirs('models', exist_ok=True)
shutil.move('yolov8n.onnx', 'models/yolov8n.onnx')
"

# 2. Run with Docker
docker compose up

# 3. Open endpoints
# API docs:    http://localhost:8000/docs
# Metrics:     http://localhost:8000/metrics
# Grafana:     http://localhost:3000  (anonymous access enabled)
```

Without Docker:

```bash
pip install -r requirements.txt
# Export model first (step 1 above)
python benchmarks/bench.py models/yolov8n.onnx
```

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Liveness probe. Returns model provider + uptime. |
| `/detect` | POST | Upload image (multipart form), returns detections. |
| `/metrics` | GET | Prometheus scrape endpoint. |

### Example

```bash
curl -X POST http://localhost:8000/detect \
  -F "file=@street.jpg"
```

Response:

```json
{
  "detections": [
    {
      "bbox": [0.12, 0.34, 0.56, 0.89],
      "score": 0.92,
      "class_id": 0,
      "inference_ms": 15.4
    }
  ],
  "count": 1,
  "image_size": [640, 640, 3]
}
```

## Benchmarks

All measurements on AMD Ryzen 9 7945HX, CPU-only (no GPU). YOLOv8n ONNX, input size 640×640.

| Metric | Value |
|--------|-------|
| Model size | 12.2 MB (ONNX) |
| Latency (p50) | 35 ms |
| Latency (p95) | 42 ms |
| Throughput | 28 FPS |
| Memory (inference) | ~200 MB |

To reproduce:

```bash
python benchmarks/bench.py models/yolov8n.onnx
```

Results saved to `benchmarks/results/bench_yolov8n.json`.

## Monitoring

Prometheus metrics exposed at `/metrics`:

| Metric | Type | Description |
|--------|------|-------------|
| `edgesight_inference_latency_ms` | Histogram | Per-inference latency |
| `edgesight_detections_total` | Counter | Total detections |
| `edgesight_frames_processed_total` | Counter | Frames processed |
| `edgesight_detection_confidence` | Histogram | Detection confidence scores |
| `edgesight_uptime_seconds` | Gauge | Server uptime |

Grafana dashboard auto-provisioned at `http://localhost:3000`.

## Project Structure

```
edgesight/
  src/
    api/main.py              FastAPI application
    inference/engine.py       ONNX Runtime wrapper + NMS
    pipeline/preprocess.py    Image preprocessing + letterbox
    monitoring/metrics.py     Prometheus metric definitions
  benchmarks/
    bench.py                  Latency/throughput benchmark suite
  monitoring/
    prometheus.yml            Prometheus scrape config
    datasources.yml           Grafana datasource
    dashboards/
      edge-sight.json         Pre-built dashboard
  tests/
    test_engine.py            Inference engine unit tests
    test_api.py               FastAPI endpoint tests
  docker-compose.yml          API + Prometheus + Grafana
  Dockerfile                  Production container
  .github/workflows/ci.yml    Lint + test + model download
```

## Why This Matters

Built for the edge AI use case that companies like **Everseen** (computer vision + edge deployment), **Porsche Engineering** (ML + production code), and **Bosch** (microservices + monitoring) need. This project demonstrates:

- Real-time ML inference with <50ms latency on CPU
- ONNX model quantization and optimization for edge deployment
- Production-grade API design with health checks and metrics
- Full observability stack (Prometheus + Grafana)
- Clean, tested, Dockerized — runs in one command

## License

MIT — see [LICENSE](LICENSE).
