import cv2
import numpy as np


def frame_to_vec(frame: np.ndarray, size: int = 64) -> np.ndarray:
    """Convert a BGR frame to a compact normalized feature vector.

    Steps:
    - Convert to grayscale
    - Resize to (size, size)
    - Scale to [0, 1], then standardize (zero mean, unit std)
    - Flatten to (size*size,)
    """
    if frame is None or frame.size == 0:
        return np.zeros((size * size,), dtype=np.float32)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    arr = small.astype(np.float32) / 255.0
    mean = float(arr.mean())
    std = float(arr.std()) + 1e-6
    norm = (arr - mean) / std
    return norm.flatten()

