"""ByteTrack (Zhang et al., 2022): Kalman filter + two-stage IoU association.

Self-contained (numpy + scipy). Boxes are x1,y1,x2,y2. Only tracks that were
updated in the current frame are returned, so lost tracks never draw ghost boxes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class TrackerConfig:
    high_thresh: float = 0.5     # detections above this: first association + may start tracks
    low_thresh: float = 0.1      # detections between low and high: second association only
    match_iou: float = 0.3       # min IoU for first-stage match
    low_match_iou: float = 0.5   # min IoU for second-stage (low-score) match
    new_track_thresh: float = 0.6
    max_age: int = 30            # frames a lost track is kept
    min_hits: int = 2            # frames before a new track is reported


# ---------------------------------------------------------------- Kalman
class KalmanXYAH:
    """Constant-velocity Kalman filter, state (x, y, aspect, h, vx, vy, va, vh)."""

    def __init__(self):
        ndim, dt = 4, 1.0
        self._F = np.eye(2 * ndim)
        for i in range(ndim):
            self._F[i, ndim + i] = dt
        self._H = np.eye(ndim, 2 * ndim)
        self._wp, self._wv = 1.0 / 20, 1.0 / 160

    def initiate(self, m):
        mean = np.r_[m, np.zeros(4)]
        h = m[3]
        std = [2 * self._wp * h, 2 * self._wp * h, 1e-2, 2 * self._wp * h,
               10 * self._wv * h, 10 * self._wv * h, 1e-5, 10 * self._wv * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        std_p = [self._wp * h, self._wp * h, 1e-2, self._wp * h]
        std_v = [self._wv * h, self._wv * h, 1e-5, self._wv * h]
        Q = np.diag(np.square(np.r_[std_p, std_v]))
        mean = self._F @ mean
        cov = self._F @ cov @ self._F.T + Q
        return mean, cov

    def update(self, mean, cov, m):
        h = mean[3]
        R = np.diag(np.square([self._wp * h, self._wp * h, 1e-1, self._wp * h]))
        S = self._H @ cov @ self._H.T + R
        K = np.linalg.solve(S, self._H @ cov).T          # P H^T S^-1
        mean = mean + K @ (m - self._H @ mean)
        cov = cov - K @ S @ K.T
        return mean, cov


def xyxy_to_xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h])


def xyah_to_xyxy(s):
    h = s[3]; w = s[2] * h
    return np.array([s[0] - w / 2, s[1] - h / 2, s[0] + w / 2, s[1] + h / 2])


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def associate(tracks, boxes, min_iou):
    """Hungarian on (1 - IoU). Returns matches [(ti, di)], unmatched track idx, unmatched det idx."""
    if not tracks or len(boxes) == 0:
        return [], list(range(len(tracks))), list(range(len(boxes)))
    t_boxes = np.array([t.box for t in tracks])
    iou = iou_matrix(t_boxes, boxes)
    r, c = linear_sum_assignment(1.0 - iou)
    matches, ut, ud = [], set(range(len(tracks))), set(range(len(boxes)))
    for i, j in zip(r, c):
        if iou[i, j] >= min_iou:
            matches.append((i, j)); ut.discard(i); ud.discard(j)
    return matches, sorted(ut), sorted(ud)


# ---------------------------------------------------------------- track
class Track:
    _next_id = 1

    def __init__(self, box, score, kf: KalmanXYAH, frame):
        self.kf = kf
        self.mean, self.cov = kf.initiate(xyxy_to_xyah(box))
        self.score = score
        self.hits = 1
        self.start_frame = self.last_frame = frame
        self.state = "new"            # new -> tracked <-> lost
        self.id = 0                   # assigned on activation

    @property
    def box(self):
        return xyah_to_xyxy(self.mean[:4])

    def predict(self):
        self.mean, self.cov = self.kf.predict(self.mean, self.cov)

    def update(self, box, score, frame):
        self.mean, self.cov = self.kf.update(self.mean, self.cov, xyxy_to_xyah(box))
        self.score, self.hits, self.last_frame = score, self.hits + 1, frame

    def activate(self):
        if self.id == 0:
            self.id = Track._next_id; Track._next_id += 1


class ByteTracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.kf = KalmanXYAH()
        self.tracked: list[Track] = []
        self.lost: list[Track] = []
        self.frame = 0
        Track._next_id = 1

    def update(self, dets: np.ndarray):
        """dets: (N,5) x1,y1,x2,y2,score. Returns list of (track_id, box(4,), score) for visible tracks."""
        c = self.cfg
        self.frame += 1
        dets = dets.reshape(-1, 5)
        hi = dets[dets[:, 4] >= c.high_thresh]
        lo = dets[(dets[:, 4] >= c.low_thresh) & (dets[:, 4] < c.high_thresh)]

        pool = self.tracked + self.lost
        for t in pool:
            t.predict()

        # stage 1: high-score detections vs tracked+lost
        m1, ut1, ud1 = associate(pool, hi[:, :4], c.match_iou)
        for ti, di in m1:
            pool[ti].update(hi[di, :4], hi[di, 4], self.frame); pool[ti].state = "tracked"
        rem = [pool[i] for i in ut1]

        # stage 2: low-score detections vs remaining TRACKED (not lost) tracks
        rem_tracked = [t for t in rem if t.state == "tracked"]
        m2, ut2, _ = associate(rem_tracked, lo[:, :4], c.low_match_iou)
        for ti, di in m2:
            rem_tracked[ti].update(lo[di, :4], lo[di, 4], self.frame)
        still_unmatched = [rem_tracked[i] for i in ut2] + [t for t in rem if t.state != "tracked"]

        # unmatched tracks become/stay lost
        for t in still_unmatched:
            t.state = "lost"

        # new tracks only from unmatched HIGH detections
        new = []
        for di in ud1:
            if hi[di, 4] >= c.new_track_thresh:
                new.append(Track(hi[di, :4], hi[di, 4], self.kf, self.frame))

        matched_ids = {id(pool[ti]) for ti, _ in m1} | {id(rem_tracked[ti]) for ti, _ in m2}
        alive = [t for t in pool if id(t) in matched_ids] + new
        self.tracked = alive
        self.lost = [t for t in still_unmatched if self.frame - t.last_frame <= c.max_age]

        out = []
        for t in self.tracked:
            if t.state == "new" and t.hits >= c.min_hits:
                t.state = "tracked"
            if t.state == "new" and self.frame == 1:
                t.hits = c.min_hits; t.state = "tracked"
            if t.state == "tracked" or (t.state == "new" and t.hits >= c.min_hits):
                t.activate()
                out.append((t.id, np.clip(t.box, 0, None), float(t.score)))
        return out
