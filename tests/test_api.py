"""
Tests for the FastAPI endpoints.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))

# Patch model path before import
import src.api.main as api_module

if not Path("models/yolov8n.onnx").exists():
    pytest.skip("Model file not found — download first", allow_module_level=True)

from src.api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "provider" in data


def test_metrics():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "edgesight" in response.text


def test_detect_no_file():
    response = client.post("/detect")
    assert response.status_code == 422


def test_detect_invalid_image():
    response = client.post("/detect", files={"file": ("test.txt", b"not an image", "text/plain")})
    assert response.status_code == 400
