"""YOLOX-Nano person detector (ONNX Runtime, CPU).

Pre/post-processing follows the official YOLOX ONNXRuntime demo:
letterbox to 416x416 (pad 114, BGR, raw 0-255, no normalisation), decode
grid/stride outputs, class-0 (person) score = obj * cls, then NMS.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class DetectorConfig:
    model_path: str = "models/yolox_nano.onnx"
    input_size: int = 416
    score_threshold: float = 0.10   # low: ByteTrack needs low-score boxes too
    nms_threshold: float = 0.45
    min_box_h: int = 40             # drop tiny boxes (pixels, original frame)
    intra_threads: int = 4


def _grids_and_strides(size: int, strides=(8, 16, 32)):
    grids, exp_strides = [], []
    for s in strides:
        n = size // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        exp_strides.append(np.full((n * n, 1), s))
    return np.concatenate(grids, 0).astype(np.float32), np.concatenate(exp_strides, 0).astype(np.float32)


class YoloxNanoDetector:
    PERSON_CLASS = 0

    def __init__(self, cfg: DetectorConfig):
        self.cfg = cfg
        path = Path(cfg.model_path)
        if not path.is_file():
            raise FileNotFoundError(f"YOLOX-Nano model not found: {path.resolve()}")
        if path.stat().st_size < 1_000_000:
            raise RuntimeError(f"{path} is too small ({path.stat().st_size} B); bad download / LFS pointer?")
        so = ort.SessionOptions()
        so.intra_op_num_threads = cfg.intra_threads
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0]
        shape = self.inp.shape
        if list(shape[2:]) != [cfg.input_size, cfg.input_size]:
            raise RuntimeError(f"Model expects {shape}, config says input_size={cfg.input_size}")
        self.grids, self.strides = _grids_and_strides(cfg.input_size)
        self._self_check()

    def _self_check(self) -> None:
        out = self.sess.run(None, {self.inp.name: np.full((1, 3, self.cfg.input_size, self.cfg.input_size), 114, np.float32)})[0]
        expected = (1, self.grids.shape[0], 85)
        if out.shape != expected:
            raise RuntimeError(f"Unexpected YOLOX output shape {out.shape}, expected {expected}")

    def _preprocess(self, frame: np.ndarray):
        s = self.cfg.input_size
        h, w = frame.shape[:2]
        r = min(s / h, s / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        canvas = np.full((s, s, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None].astype(np.float32))
        return blob, r

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Return float32 array (N,5): x1,y1,x2,y2,score for persons."""
        blob, r = self._preprocess(frame)
        pred = self.sess.run(None, {self.inp.name: blob})[0][0].copy()
        pred[:, :2] = (pred[:, :2] + self.grids) * self.strides
        pred[:, 2:4] = np.exp(pred[:, 2:4]) * self.strides
        scores = pred[:, 4] * pred[:, 5 + self.PERSON_CLASS]
        keep = scores >= self.cfg.score_threshold
        if not keep.any():
            return np.zeros((0, 5), np.float32)
        p, sc = pred[keep], scores[keep]
        cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1) / r
        H, W = frame.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H - 1)
        xywh = np.stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], 1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), sc.tolist(), self.cfg.score_threshold, self.cfg.nms_threshold)
        idx = np.array(idx).reshape(-1)
        out = np.concatenate([boxes[idx], sc[idx, None]], 1).astype(np.float32)
        out = out[(out[:, 3] - out[:, 1]) >= self.cfg.min_box_h]
        return out
