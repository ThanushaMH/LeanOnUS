"""Real face stage: YuNet detection + SFace embedding (OpenCV). Fails loudly if models are missing.

NOTE: written against the documented OpenCV API (cv2.FaceDetectorYN / cv2.FaceRecognizerSF);
validate on your machine with scripts/feasibility.py before trusting results.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .evidence import FaceSample, normalize


class FaceStage(Protocol):
    def extract(self, frame: np.ndarray, box: np.ndarray, frame_idx: int) -> FaceSample | None: ...


@dataclass
class FaceConfig:
    yunet_path: str = "models/face_detection_yunet_2023mar.onnx"
    sface_path: str = "models/face_recognition_sface_2021dec.onnx"
    detect_score: float = 0.7
    min_face_px: int = 40
    min_blur_var: float = 15.0
    head_fraction: float = 0.45      # search only the top part of the person box
    pad: float = 0.10
    min_crop_h: int = 320            # upscale small crops so YuNet sees larger faces
    frontal_yaw: float = 0.20        # |yaw proxy| below -> frontal
    three_quarter_yaw: float = 0.50  # below -> three_quarter, else profile
    pose_weight_frontal: float = 1.0
    pose_weight_three_quarter: float = 0.7
    pose_weight_profile: float = 0.4
    embedder: str = "sface"          # "sface" | "arcface" (ArcFace = allowed backup if SFace separation is poor)
    arcface_path: str = "models/w600k_mbf.onnx"


def _check_model(path: str) -> Path:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Model missing: {p.resolve()} (run scripts/download_models.py)")
    head = p.read_bytes()[:64]
    if head.startswith(b"version https://git-lfs") or p.stat().st_size < 100_000:
        raise RuntimeError(f"{p} looks like a Git-LFS pointer or a truncated download ({p.stat().st_size} B)")
    return p


def yaw_proxy(lm: np.ndarray) -> float:
    """lm: 5x2 (right eye, left eye, nose, right mouth, left mouth). ~0 frontal, |.|>0.5 profile."""
    eye_mid = (lm[0] + lm[1]) / 2
    d = max(float(np.linalg.norm(lm[1] - lm[0])), 1e-6)
    return float((lm[2][0] - eye_mid[0]) / d)


class YuNetSFaceStage:
    def __init__(self, cfg: FaceConfig):
        self.cfg = cfg
        self.det = cv2.FaceDetectorYN.create(str(_check_model(cfg.yunet_path)), "", (320, 320), cfg.detect_score, 0.3, 50)
        self.rec = cv2.FaceRecognizerSF.create(str(_check_model(cfg.sface_path)), "")

    def _embed(self, crop, face_row) -> np.ndarray:
        aligned = self.rec.alignCrop(crop, face_row)
        return normalize(self.rec.feature(aligned).reshape(-1).astype(np.float64))

    def _pose(self, lm):
        c = self.cfg
        a = abs(yaw_proxy(lm))
        if a < c.frontal_yaw:
            return "frontal", c.pose_weight_frontal
        if a < c.three_quarter_yaw:
            return "three_quarter", c.pose_weight_three_quarter
        return "profile", c.pose_weight_profile

    def extract(self, frame, box, frame_idx):
        c = self.cfg
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box]
        bw, bh = x2 - x1, y2 - y1
        px, py = c.pad * bw, c.pad * bh
        xa, xb = int(max(0, x1 - px)), int(min(W, x2 + px))
        ya, yb = int(max(0, y1 - py)), int(min(H, y1 + c.head_fraction * bh + py))
        crop = frame[ya:yb, xa:xb]
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            return None
        scale = max(1.0, c.min_crop_h / crop.shape[0])
        if scale > 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        self.det.setInputSize((crop.shape[1], crop.shape[0]))
        _, faces = self.det.detect(crop)
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda r: float(r[14]) * float(r[2]) * float(r[3]))     # best face in the head crop
        score, fw = float(f[14]), float(f[2]) / scale
        if score < c.detect_score or fw < c.min_face_px:
            return None
        fx, fy, fw_c, fh_c = [int(max(0, v)) for v in f[:4]]
        roi = crop[fy:fy + fh_c, fx:fx + fw_c]
        if roi.size == 0:
            return None
        blur = float(cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        if blur < c.min_blur_var:
            return None
        pose, pw = self._pose(f[4:14].reshape(5, 2))
        emb = self._embed(crop, f)
        quality = score * min(1.0, fw / 80.0) * min(1.0, blur / 100.0) * pw
        return FaceSample(emb, max(quality, 1e-3), pose, frame_idx)


# ArcFace 112x112 reference landmarks (right eye, left eye, nose, right mouth, left mouth) in image order.
ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                             [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def arcface_align(img: np.ndarray, lm5: np.ndarray, size: int = 112) -> np.ndarray:
    """Similarity-transform the face so its 5 landmarks match the ArcFace template."""
    M, _ = cv2.estimateAffinePartial2D(lm5.astype(np.float32), ARCFACE_TEMPLATE, method=cv2.LMEDS)
    if M is None:
        raise RuntimeError("could not estimate alignment transform")
    return cv2.warpAffine(img, M, (size, size), borderValue=0)


class YuNetArcFaceStage(YuNetSFaceStage):
    """Same detection/quality logic; ArcFace (insightface w600k_mbf.onnx) embeddings via onnxruntime.
    Model licence is non-commercial research use."""

    def __init__(self, cfg: FaceConfig):
        import onnxruntime as ort
        self.cfg = cfg
        self.det = cv2.FaceDetectorYN.create(str(_check_model(cfg.yunet_path)), "", (320, 320), cfg.detect_score, 0.3, 50)
        self.sess = ort.InferenceSession(str(_check_model(cfg.arcface_path)), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0]
        out = self.sess.run(None, {self.inp.name: np.zeros((1, 3, 112, 112), np.float32)})[0]
        if out.ndim != 2 or out.shape[1] < 128:
            raise RuntimeError(f"Unexpected ArcFace output shape {out.shape}")

    def _embed(self, crop, face_row) -> np.ndarray:
        aligned = arcface_align(crop, np.asarray(face_row[4:14], dtype=np.float32).reshape(5, 2))
        blob = ((aligned[:, :, ::-1].astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
        return normalize(self.sess.run(None, {self.inp.name: np.ascontiguousarray(blob)})[0].reshape(-1).astype(np.float64))


def make_face_stage(cfg: FaceConfig):
    if cfg.embedder == "sface":
        return YuNetSFaceStage(cfg)
    if cfg.embedder == "arcface":
        return YuNetArcFaceStage(cfg)
    raise ValueError(f"face.embedder must be 'sface' or 'arcface', got {cfg.embedder!r}")
