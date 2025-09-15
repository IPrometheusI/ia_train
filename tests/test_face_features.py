import os
import sys
import numpy as np

# Ensure repo root is on path for imports
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.face_features import landmarks_to_vec


class FakePoint:
    def __init__(self, x: float, y: float):
        self.x = float(x)
        self.y = float(y)


class FakeLandmarks:
    def __init__(self, pts):
        self.landmark = [FakePoint(x, y) for x, y in pts]


def test_vector_shape_and_finiteness():
    pts = [(0.0, 0.0), (1.0, 2.0), (2.0, 4.0), (3.0, 6.0)]
    lm = FakeLandmarks(pts)
    vec = landmarks_to_vec(lm)
    assert vec.shape == (len(pts) * 2,)
    assert np.isfinite(vec).all()


def test_zero_mean_unit_std_per_axis():
    pts = [(x, 2 * x + 1) for x in range(10)]
    lm = FakeLandmarks(pts)
    vec = landmarks_to_vec(lm)
    arr = vec.reshape(-1, 2)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    assert np.allclose(mean, [0.0, 0.0], atol=1e-6)
    assert np.allclose(std, [1.0, 1.0], rtol=1e-5, atol=1e-5)


def test_invariance_to_affine_per_axis():
    pts = [(x, 10 - x) for x in np.linspace(-5, 5, 21)]
    lm1 = FakeLandmarks(pts)
    # Apply translation and scaling per-axis.
    # Using positive scales: standardization is invariant
    # to positive scaling and translation per axis.
    pts2 = [(2 * x + 7, 3 * y - 5) for x, y in pts]
    lm2 = FakeLandmarks(pts2)
    v1 = landmarks_to_vec(lm1)
    v2 = landmarks_to_vec(lm2)
    # Standardization removes mean and scale per axis; results should match closely
    assert np.allclose(v1, v2, atol=1e-5)


def test_constant_points_yield_zero_vector():
    pts = [(1.0, 2.0)] * 5
    lm = FakeLandmarks(pts)
    vec = landmarks_to_vec(lm)
    assert np.allclose(vec, 0.0)
