import math
from typing import Tuple

import cv2
import numpy as np


def _to_gray_and_resize(frame: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    if frame is None or frame.size == 0:
        return np.zeros(size, dtype=np.uint8)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def _hog_features(gray_64: np.ndarray) -> np.ndarray:
    """HOG descriptor on a 64x64 grayscale image.

    Uses OpenCV HOGDescriptor with a small window; robust to small shifts.
    """
    win_size = (64, 64)
    block_size = (16, 16)
    block_stride = (8, 8)
    cell_size = (8, 8)
    nbins = 9
    hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
    desc = hog.compute(gray_64)
    if desc is None:
        return np.zeros((nbins,), dtype=np.float32)
    return desc.flatten().astype(np.float32)


def _color_hist_hsv(frame: np.ndarray) -> np.ndarray:
    """Concatenate HSV histograms (H:18, S:8, V:8) normalized to L1=1."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # H ranges to [0,180) in OpenCV
    h_hist = cv2.calcHist([hsv], [0], None, [18], [0, 180])
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256])
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256])
    hist = np.concatenate(
        [h_hist.flatten(), s_hist.flatten(), v_hist.flatten()]
    ).astype(np.float32)
    s = hist.sum()
    if s > 0:
        hist /= s
    return hist


def _hu_moments(gray: np.ndarray) -> np.ndarray:
    """7 Hu moments with log transform and sign preserved."""
    m = cv2.moments(gray)
    hu = cv2.HuMoments(m).flatten().astype(np.float32)
    # log-scale with sign
    hu = np.array(
        [math.copysign(1.0, x) * math.log10(abs(x) + 1e-12) for x in hu],
        dtype=np.float32,
    )
    return hu


def _orb_stats(gray: np.ndarray) -> np.ndarray:
    """ORB keypoint statistics: count, mean response, std response."""
    orb = cv2.ORB_create(nfeatures=200, edgeThreshold=15, patchSize=31)
    kps, _ = orb.detectAndCompute(gray, None)
    if not kps:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)
    responses = np.array([kp.response for kp in kps], dtype=np.float32)
    return np.array(
        [float(len(kps)), float(responses.mean()), float(responses.std() + 1e-6)],
        dtype=np.float32,
    )


def _edge_density(gray: np.ndarray) -> np.ndarray:
    """Fraction of edge pixels via Canny."""
    edges = cv2.Canny(gray, 80, 160)
    frac = float((edges > 0).mean())
    return np.array([frac], dtype=np.float32)


def _focus_measure(gray: np.ndarray) -> np.ndarray:
    """Variance of Laplacian as a basic focus/texture measure."""
    fm = cv2.Laplacian(gray, cv2.CV_32F).var()
    return np.array([float(fm)], dtype=np.float32)


def _lbp_hist(gray: np.ndarray, radius: int = 1, neighbors: int = 8) -> np.ndarray:
    """Uniform LBP histogram without scikit-image.

    - Uses circular neighborhood approximated by integer offsets for speed.
    - Returns normalized histogram of uniform patterns + 1 bin for non-uniform.
    """
    h, w = gray.shape
    # Offsets for 8-neighborhood at radius r (integer grid)
    offsets = [
        (0, -radius),
        (radius, -radius),
        (radius, 0),
        (radius, radius),
        (0, radius),
        (-radius, radius),
        (-radius, 0),
        (-radius, -radius),
    ]
    # Pad to avoid bounds checks
    pad = radius
    g = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    center = g[pad : pad + h, pad : pad + w]
    codes = np.zeros((h, w), dtype=np.uint8)
    for idx, (dx, dy) in enumerate(offsets):
        neigh = g[pad + dy : pad + dy + h, pad + dx : pad + dx + w]
        bit = (neigh >= center).astype(np.uint8)
        codes |= bit << idx

    # Count uniform patterns (<=2 bitwise transitions in circular code)
    # Precompute lookup for 256 codes
    def transitions(x: int) -> int:
        b = ((x << 1) | (x >> 7)) & 0xFF  # rotate left 1
        return bin((x ^ b) & 0xFF).count("1")

    uniform_lut = np.zeros(256, dtype=np.uint8)
    uniform_map = {}
    uidx = 0
    for v in range(256):
        if transitions(v) <= 2:
            uniform_lut[v] = 1
            uniform_map[v] = uidx
            uidx += 1
    n_uniform = uidx

    hist = np.zeros(n_uniform + 1, dtype=np.float32)
    flat = codes.flatten()
    for val in flat:
        if uniform_lut[val]:
            hist[uniform_map[val]] += 1.0
        else:
            hist[-1] += 1.0
    s = hist.sum()
    if s > 0:
        hist /= s
    return hist


def _gabor_stats(gray: np.ndarray) -> np.ndarray:
    """Gabor filter bank responses (mean, std per kernel).

    4 orientations x 2 frequencies -> 8 kernels -> 16 features.
    """
    grayf = gray.astype(np.float32) / 255.0
    thetas = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    lambdas = [8.0, 16.0]
    sigmas = [3.0, 4.0]
    features = []
    for th in thetas:
        for lam, sig in zip(lambdas, sigmas):
            k = cv2.getGaborKernel(
                (15, 15), sigma=sig, theta=th, lambd=lam, gamma=0.5, psi=0
            )
            resp = cv2.filter2D(grayf, cv2.CV_32F, k)
            features.extend([float(resp.mean()), float(resp.std() + 1e-6)])
    return np.array(features, dtype=np.float32)


def frame_to_vec(
    frame: np.ndarray, size: int = 64, feature_set: str = "extended"
) -> np.ndarray:
    """Convert a BGR frame to a robust feature vector.

    feature_set options:
    - "basic": HOG + HSV hist + Hu + ORB stats + edges + focus
    - "extended" (default): basic + LBP(hist) + Gabor stats + simple shape stats
    """
    if frame is None or frame.size == 0:
        return np.zeros((size * size,), dtype=np.float32)

    gray64 = _to_gray_and_resize(frame, (64, 64))
    hog = _hog_features(gray64)
    color = _color_hist_hsv(frame)
    hu = _hu_moments(gray64)
    orb = _orb_stats(gray64)
    edg = _edge_density(gray64)
    foc = _focus_measure(gray64)

    parts = [hog, color, hu, orb, edg, foc]

    if feature_set == "extended":
        lbp = _lbp_hist(gray64, radius=1, neighbors=8)
        gbr = _gabor_stats(gray64)
        # simple shape stats from largest contour on Canny
        edges = cv2.Canny(gray64, 80, 160)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            area = float(cv2.contourArea(c))
            x, y, w, h = cv2.boundingRect(c)
            aspect = float(w) / float(h + 1e-6)
            extent = area / float(w * h + 1e-6)
        else:
            area = 0.0
            aspect = 0.0
            extent = 0.0
        shape = np.array([area, aspect, extent], dtype=np.float32)
        parts.extend([lbp, gbr, shape])

    vec = np.concatenate(parts).astype(np.float32)
    return vec
