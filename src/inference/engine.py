"""
EdgeSight — Real-Time Edge AI Pipeline.
YOLOv8 ONNX inference engine with NMS post-processing.
"""
import time
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import onnxruntime as ort


class InferenceEngine:
    """ONNX Runtime wrapper for YOLOv8 object detection.

    Handles raw YOLOv8 ONNX output (1, 84, 8400) with proper NMS decoding.
    """

    def __init__(
        self,
        model_path: str,
        use_gpu: bool = False,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        input_size: Tuple[int, int] = (640, 640),
    ):
        """
        Args:
            model_path: Path to ONNX model file.
            use_gpu: If True, use CUDA/GPU execution provider.
            conf_threshold: Minimum confidence score for detections.
            iou_threshold: NMS IoU threshold.
            input_size: Model input size (width, height).
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_gpu
            else ["CPUExecutionProvider"]
        )

        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=providers,
        )

        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_width, self.input_height = input_size

        # Warm-up run
        dummy = np.random.randn(*self.input_shape).astype(np.float32)
        self.session.run(self.output_names, {self.input_name: dummy})

    def predict(self, image: np.ndarray) -> List[dict]:
        """
        Run inference on a preprocessed image.

        Args:
            image: Preprocessed image array (1, 3, H, W) in float32.

        Returns:
            List of detection dicts: {bbox: [x1,y1,x2,y2], score: float, class_id: int}
        """
        start = time.perf_counter()
        outputs = self.session.run(self.output_names, {self.input_name: image})
        elapsed_ms = (time.perf_counter() - start) * 1000

        detections = self._parse_yolov8_output(outputs[0])
        for d in detections:
            d["inference_ms"] = round(elapsed_ms, 3)

        return detections

    def _parse_yolov8_output(self, output: np.ndarray) -> List[dict]:
        """
        Parse raw YOLOv8 ONNX output with NMS.

        Raw output shape: (1, 84, 8400)
        - 84 channels = 4 bbox (cx,cy,w,h) + 80 COCO class scores
        - 8400 = grid cells across 3 detection heads (80x80 + 40x40 + 20x20)
        """
        output = output[0]  # Remove batch dim → (84, 8400)
        output = output.T  # → (8400, 84)

        # Split bbox and class scores
        bbox_raw = output[:, :4]  # (8400, 4): cx, cy, w, h
        scores_raw = output[:, 4:]  # (8400, 80): class scores

        # Get max class score and class ID per prediction
        class_ids = np.argmax(scores_raw, axis=1)
        scores = np.max(scores_raw, axis=1)

        # Filter by confidence
        mask = scores > self.conf_threshold
        bbox_raw = bbox_raw[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        if len(bbox_raw) == 0:
            return []

        # Convert cx,cy,w,h → x1,y1,x2,y2 (normalized 0-1)
        cx, cy, w, h = bbox_raw[:, 0], bbox_raw[:, 1], bbox_raw[:, 2], bbox_raw[:, 3]
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        boxes = np.stack([x1, y1, x2, y2], axis=1)

        # Apply NMS
        keep = self._nms(boxes, scores, self.iou_threshold)

        results = []
        for i in keep:
            results.append({
                "bbox": [float(boxes[i, 0]), float(boxes[i, 1]),
                         float(boxes[i, 2]), float(boxes[i, 3])],
                "score": float(scores[i]),
                "class_id": int(class_ids[i]),
            })

        return results

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
        """Non-maximum suppression. Returns indices to keep."""
        if len(boxes) == 0:
            return []

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)

        order = scores.argsort()[::-1]
        keep = []

        while len(order) > 0:
            i = order[0]
            keep.append(i)

            if len(order) == 1:
                break

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)

            remaining = np.where(iou <= iou_threshold)[0]
            order = order[remaining + 1]

        return keep

    @property
    def provider(self) -> str:
        return self.session.get_providers()[0]


def load_and_quantize_model(
    weights_path: str,
    output_path: str,
    input_size: Tuple[int, int] = (640, 640),
) -> str:
    """
    Load a YOLOv8 PyTorch model and export to quantized ONNX.

    Requires: pip install ultralytics
    """
    from ultralytics import YOLO

    model = YOLO(weights_path)

    # Export to ONNX with INT8 quantization
    model.export(
        format="onnx",
        imgsz=input_size[0],
        half=False,
        int8=True,
        simplify=True,
    )

    # Rename to output path
    onnx_path = weights_path.replace(".pt", ".onnx")
    if output_path != onnx_path:
        import shutil

        shutil.move(onnx_path, output_path)

    print(f"Quantized ONNX model saved to {output_path}")
    return output_path


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python engine.py <model.onnx>")
        sys.exit(1)

    engine = InferenceEngine(sys.argv[1])
    print(f"Loaded model on {engine.provider}")
    print(f"Input shape: {engine.input_shape}")

    # Quick benchmark
    dummy = np.random.randn(*engine.input_shape).astype(np.float32)
    for _ in range(10):
        engine.predict(dummy)

    detections = engine.predict(dummy)
    print(f"Detections: {len(detections)}, first: {detections[0] if detections else 'none'}")
