"""
EdgeSight Benchmarks — Measure inference performance across configurations.
"""
import json
import time
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.engine import InferenceEngine


def run_benchmark(model_path: str, num_warmup: int = 10, num_runs: int = 100):
    """Benchmark inference latency and throughput."""
    engine = InferenceEngine(model_path)
    input_shape = engine.input_shape

    # Warmup
    for _ in range(num_warmup):
        dummy = np.random.randn(*input_shape).astype(np.float32)
        engine.predict(dummy)

    # Timed runs
    latencies = []
    start = time.perf_counter()
    for _ in range(num_runs):
        dummy = np.random.randn(*input_shape).astype(np.float32)
        t0 = time.perf_counter()
        engine.predict(dummy)
        latencies.append((time.perf_counter() - t0) * 1000)
    elapsed = time.perf_counter() - start

    latencies = sorted(latencies)
    results = {
        "model": Path(model_path).name,
        "provider": engine.provider,
        "input_shape": list(input_shape),
        "warmup_runs": num_warmup,
        "benchmark_runs": num_runs,
        "total_time_seconds": round(elapsed, 3),
        "throughput_fps": round(num_runs / elapsed, 1),
        "latency_ms": {
            "p50": round(latencies[len(latencies) // 2], 3),
            "p95": round(latencies[int(len(latencies) * 0.95)], 3),
            "p99": round(latencies[int(len(latencies) * 0.99)], 3),
            "min": round(min(latencies), 3),
            "max": round(max(latencies), 3),
            "mean": round(sum(latencies) / len(latencies), 3),
        },
    }

    # Save
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"bench_{Path(model_path).stem}.json"
    out_file.write_text(json.dumps(results, indent=2))

    print(f"Results saved to {out_file}")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        model = "models/yolov8n.onnx"
    else:
        model = sys.argv[1]

    run_benchmark(model)
