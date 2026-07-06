"""
EdgeSight API — FastAPI server exposing inference endpoints.
"""
import time
from contextlib import asynccontextmanager
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge, Histogram, generate_latest
from starlette.responses import Response

from src.inference.engine import InferenceEngine
from src.pipeline.preprocess import preprocess_image
from src.monitoring.metrics import (
    inference_latency,
    detection_count,
    frames_processed,
    model_confidence,
    uptime_seconds,
)

# --- Globals ---
engine: Optional[InferenceEngine] = None
MODEL_PATH = "models/yolov8n.onnx"
start_time = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    global engine
    engine = InferenceEngine(MODEL_PATH, use_gpu=False)
    print(f"Model loaded on {engine.provider}")
    yield
    engine = None


app = FastAPI(
    title="EdgeSight",
    description="Real-time edge AI inference pipeline",
    version="0.1.0",
    lifespan=lifespan,
)


# --- Endpoints ---

@app.get("/health")
async def health():
    """Liveness/readiness probe."""
    return {
        "status": "healthy",
        "model": str(engine.model_path.name) if engine else "not loaded",
        "provider": engine.provider if engine else "none",
        "uptime_seconds": round(time.time() - start_time),
    }


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    """
    Upload an image file, return detected objects.
    """
    if not engine:
        raise HTTPException(503, "Model not loaded")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(400, "Invalid image")

    # Preprocess
    tensor = preprocess_image(image)
    detections = engine.predict(tensor)

    # Metrics
    frames_processed.inc()
    detection_count.inc(len(detections))
    if detections:
        model_confidence.observe(np.mean([d["score"] for d in detections]))

    return JSONResponse(
        {
            "detections": detections,
            "count": len(detections),
            "image_size": list(image.shape),
        }
    )


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    uptime_seconds.set(time.time() - start_time)
    return Response(generate_latest(), media_type="text/plain")
