"""Identity manager: binds tracks to persistent worker IDs using face evidence.

Principles
* Identity is bound to the FACE, not the track.
* A NEW worker needs positive evidence of a different person; absence of
  evidence never creates one.
* Two simultaneously visible confirmed tracks never share a worker (cannot-link).
* Every decision is recorded so the render pass can relabel frames retroactively.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .evidence import EvidenceBuffer, FaceSample
from .gallery import Gallery, Worker


@dataclass
class IdentityConfig:
    accept_thr: float = 0.45          # cosine; calibrate per embedder
    reject_thr: float = 0.30
    margin: float = 0.08
    split_thr: float = 0.20           # sample below this vs the track template counts as disagreeing
    min_samples: int = 3
    new_min_samples: int = 5
    new_min_non_profile: int = 2
    top_k: int = 10
    gallery_max_templates: int = 12
    gallery_update_interval: int = 30


@dataclass
class TrackState:
    track_id: int
    first_frame: int
    last_frame: int
    buffer: EvidenceBuffer
    worker_id: str | None = None
    status: str = "UNKNOWN"           # UNKNOWN | PENDING | PROBABLE | CONFIRMED
    probable_score: float | None = None
    live: bool = True


class IdentityManager:
    def __init__(self, cfg: IdentityConfig | None = None):
        self.cfg = cfg or IdentityConfig()
        self.gallery = Gallery(self.cfg.gallery_max_templates)
        self.tracks: dict[int, TrackState] = {}
        self.events: list[dict] = []

    # ------------------------------------------------------------ public
    def process_frame(self, frame: int, observations: dict[int, FaceSample | None]) -> None:
        """observations: every ACTIVE track id this frame -> FaceSample or None (no usable face)."""
        c = self.cfg
        for tid in observations:
            if tid not in self.tracks:
                self.tracks[tid] = TrackState(tid, frame, frame, EvidenceBuffer(c.top_k))
                self._event(frame, "ENTER", tid, None)
            self.tracks[tid].last_frame = frame
            self.tracks[tid].live = True
        for tid, ts in self.tracks.items():
            if ts.live and tid not in observations:
                ts.live = False
                self._event(frame, "EXIT", tid, ts.worker_id)

        for tid in sorted(observations):
            s = observations[tid]
            if s is not None:
                self._add_sample(self.tracks[tid], s, frame)
        for tid in sorted(observations):
            self._resolve(self.tracks[tid], frame)
        self._update_worker_status(frame)

    def final_mapping(self) -> dict[int, dict]:
        return {tid: {"worker_id": ts.worker_id, "status": ts.status, "score": ts.probable_score}
                for tid, ts in self.tracks.items()}

    # ------------------------------------------------------------ internals
    def _event(self, frame, kind, tid, wid, **extra):
        self.events.append({"frame": frame, "event": kind, "track_id": tid, "worker_id": wid, **extra})

    def _add_sample(self, ts: TrackState, s: FaceSample, frame: int) -> None:
        c = self.cfg
        if len(ts.buffer) >= c.min_samples:
            if ts.buffer.check(s, c.split_thr):
                # likely ID swap: start a fresh segment seeded with the disagreeing samples
                ts.buffer.reset_to_held()
                ts.worker_id, ts.status, ts.probable_score = None, "UNKNOWN", None
                self._event(frame, "SEGMENT_SPLIT", ts.track_id, None)
                return
            if ts.buffer.recent and ts.buffer.recent[-1]:
                return                               # outlier: held out of the template
        ts.buffer.add(s)

    def _live_confirmed_workers(self, exclude_tid: int) -> set[str]:
        return {t.worker_id for t in self.tracks.values()
                if t.live and t.status == "CONFIRMED" and t.worker_id and t.track_id != exclude_tid}

    def _resolve(self, ts: TrackState, frame: int) -> None:
        c, g = self.cfg, self.gallery
        n = len(ts.buffer)

        if ts.status == "CONFIRMED":
            w = g.workers[ts.worker_id]
            tpl = ts.buffer.template()
            if (tpl is not None and n >= c.min_samples and w.score(tpl) >= c.accept_thr
                    and frame - w.last_template_frame >= c.gallery_update_interval):
                g.add_template(w, tpl, frame)
            return

        blocked = self._live_confirmed_workers(ts.track_id)
        candidates = {wid: w for wid, w in g.workers.items() if wid not in blocked}
        tpl = ts.buffer.template() if n >= c.min_samples else None

        if tpl is not None:
            if not g.workers:                                        # very first person
                self._confirm_new(ts, tpl, frame); return
            scores = sorted(((w.score(tpl), wid) for wid, w in candidates.items()), reverse=True)
            if scores:
                best, best_id = scores[0]
                second = scores[1][0] if len(scores) > 1 else None
                if best >= c.accept_thr and (second is None or best - second >= c.margin):
                    self._confirm_existing(ts, g.workers[best_id], tpl, best, frame); return
                if (best < c.reject_thr and n >= c.new_min_samples
                        and ts.buffer.non_profile_count() >= c.new_min_non_profile):
                    self._confirm_new(ts, tpl, frame); return
            else:                                                    # every known worker is on screen elsewhere
                self._confirm_new(ts, tpl, frame); return

        # undecided: probable label if exactly one absent worker and one unresolved track
        absent = [w for w in candidates.values() if w.status == "ABSENT"]
        unresolved_live = [t for t in self.tracks.values() if t.live and t.status != "CONFIRMED"]
        if len(absent) == 1 and len(unresolved_live) == 1:
            ts.status, ts.worker_id = "PROBABLE", absent[0].worker_id
            ts.probable_score = None if tpl is None else absent[0].score(tpl)
        else:
            ts.status, ts.worker_id, ts.probable_score = ("PENDING" if n else "UNKNOWN"), None, None

    def _confirm_new(self, ts: TrackState, tpl, frame: int) -> None:
        w = self.gallery.create(tpl, frame)
        ts.worker_id, ts.status, ts.probable_score = w.worker_id, "CONFIRMED", None
        self._event(frame, "NEW_PERSON", ts.track_id, w.worker_id)

    def _confirm_existing(self, ts: TrackState, w: Worker, tpl, score, frame: int) -> None:
        ts.worker_id, ts.status, ts.probable_score = w.worker_id, "CONFIRMED", score
        absence = None if w.absent_since is None else frame - w.absent_since
        self.gallery.add_template(w, tpl, frame)
        self._event(frame, "REIDENTIFIED", ts.track_id, w.worker_id,
                    absence_frames=absence, similarity=round(float(score), 3))

    def _update_worker_status(self, frame: int) -> None:
        live = {t.worker_id for t in self.tracks.values() if t.live and t.status == "CONFIRMED" and t.worker_id}
        for wid, w in self.gallery.workers.items():
            if wid in live:
                w.status, w.last_seen, w.absent_since = "ACTIVE", frame, None
            elif w.status == "ACTIVE":
                w.status, w.absent_since = "ABSENT", frame
