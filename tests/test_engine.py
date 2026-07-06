"""
Tests for the ONNX inference engine.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.engine import InferenceEngine


MODEL_PATH = "models/yolov8n.onnx"


@pytest.fixture
def engine():
    """Load model. Skip if model file missing (CI without weights)."""
    if not Path(MODEL_PATH).exists():
        pytest.skip("Model file not found — download first")
    return InferenceEngine(MODEL_PATH)


def test_model_loads(engine):
    assert engine is not None
    assert "CPU" in engine.provider or "CUDA" in engine.provider


def test_input_shape(engine):
    shape = engine.input_shape
    assert len(shape) == 4  # (batch, channel, height, width)
    assert shape[0] in (1, -1)  # dynamic or fixed batch


def test_predict_shape(engine):
    dummy = np.random.randn(*engine.input_shape).astype(np.float32)
    if engine.input_shape[0] == -1:
        dummy = np.random.randn(1, *engine.input_shape[1:]).astype(np.float32)

    results = engine.predict(dummy)
    assert isinstance(results, list)


def test_benchmark_latency(engine):
    """Ensure inference latency is under 200ms (CPU)."""
    dummy = np.random.randn(*engine.input_shape).astype(np.float32)
    if engine.input_shape[0] == -1:
        dummy = np.random.randn(1, *engine.input_shape[1:]).astype(np.float32)

    import time

    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        engine.predict(dummy)
        times.append((time.perf_counter() - t0) * 1000)

    avg = sum(times) / len(times)
    assert avg < 200, f"Inference too slow: {avg:.1f}ms avg"
