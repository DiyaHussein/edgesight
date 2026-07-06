"""
Preprocessing pipeline for YOLOv8 inference.
"""
from typing import Tuple

import cv2
import numpy as np


# YOLOv8 expected input size
DEFAULT_SIZE: Tuple[int, int] = (640, 640)

# ImageNet mean/std for normalization
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = DEFAULT_SIZE,
    normalize: bool = True,
) -> np.ndarray:
    """
    Preprocess an image for YOLOv8 ONNX inference.

    Args:
        image: BGR image from cv2 (H, W, 3).
        target_size: Target (width, height) to resize to.
        normalize: Apply ImageNet normalization.

    Returns:
        Float32 tensor of shape (1, 3, H, W) ready for inference.
    """
    # Resize maintaining aspect ratio with letterbox padding
    img = letterbox(image, target_size)

    # BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # HWC to CHW
    img = img.transpose(2, 0, 1)

    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0

    if normalize:
        img = (img - MEAN[:, None, None]) / STD[:, None, None]

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    return img.astype(np.float32)


def letterbox(
    image: np.ndarray,
    target_size: Tuple[int, int],
    color: Tuple[int, int, int] = (114, 114, 114),
) -> np.ndarray:
    """
    Resize image with letterbox padding to target_size (width, height).
    """
    h, w = image.shape[:2]
    tw, th = target_size

    # Scale
    scale = min(tw / w, th / h)
    nw, nh = int(w * scale), int(h * scale)

    # Resize
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)

    # Pad
    canvas = np.full((th, tw, 3), color, dtype=np.uint8)
    dx, dy = (tw - nw) // 2, (th - nh) // 2
    canvas[dy : dy + nh, dx : dx + nw] = resized

    return canvas


def draw_detections(
    image: np.ndarray,
    detections: list,
    class_names: dict = None,
) -> np.ndarray:
    """
    Draw bounding boxes and labels on an image.

    Args:
        image: BGR image (H, W, 3).
        detections: List of detection dicts with bbox, score, class_id.
        class_names: Optional dict mapping class_id to label name.

    Returns:
        Annotated BGR image.
    """
    img = image.copy()

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        score = det["score"]
        class_id = det.get("class_id", 0)

        # Green box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Label
        label = class_names.get(class_id, f"cls_{class_id}") if class_names else f"cls_{class_id}"
        text = f"{label} {score:.2f}"
        cv2.putText(img, text, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    return img
