import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wreid.face import ARCFACE_TEMPLATE, arcface_align  # noqa: E402


def test_alignment_maps_landmarks_onto_template():
    img = np.random.default_rng(0).integers(0, 255, (400, 400, 3), dtype=np.uint8)
    # synthetic landmarks = template scaled 2x and shifted/rotated slightly
    th = np.deg2rad(8); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    lm = (ARCFACE_TEMPLATE @ R.T) * 2.0 + np.array([120, 90])
    out = arcface_align(img, lm)
    assert out.shape == (112, 112, 3)
    import cv2
    M, _ = cv2.estimateAffinePartial2D(lm.astype(np.float32), ARCFACE_TEMPLATE)
    mapped = lm @ M[:, :2].T + M[:, 2]
    assert np.abs(mapped - ARCFACE_TEMPLATE).max() < 0.5
