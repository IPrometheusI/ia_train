import numpy as np
from typing import Iterable


def landmarks_to_vec(landmarks: "Iterable") -> np.ndarray:
    """Convert face landmarks to a normalized flat vector.

    - Extract (x, y) for all landmarks.
    - Center by mean and scale by std to improve robustness.
    """
    pts = np.array([(lm.x, lm.y) for lm in landmarks.landmark], dtype=np.float32)
    mean = pts.mean(axis=0)
    std = pts.std(axis=0) + 1e-6
    norm = (pts - mean) / std
    return norm.flatten()
