"""Two-pass pipeline: (1) detect -> track -> face evidence -> identity; (2) render with FINAL identities."""

from __future__ import annotations

import html
import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from .detector import DetectorConfig, YoloxNanoDetector
from .face import FaceConfig, FaceStage, make_face_stage
from .identity import IdentityConfig, IdentityManager
from .tracker import ByteTracker, TrackerConfig

OUTPUT_FILES = (
    "annotated.mp4",
    "annotated_raw.mp4",
    "events.jsonl",
    "frames.csv",
    "summary.json",
    "timeline.png",
    "report.html",
)


@dataclass
class PipelineConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    identity: IdentityConfig = field(default_factory=IdentityConfig)
    face: FaceConfig = field(default_factory=FaceConfig)
    face_interval: int = 3
    models_dir: str = "models"


def load_config(path: str | Path | None) -> PipelineConfig:
    if path is None:
        return PipelineConfig()
    raw = yaml.safe_load(Path(path).read_text()) or {}
    known = {"detector", "tracker", "identity", "face", "pipeline"}
    if set(raw) - known:
        raise ValueError(f"Unknown config sections: {set(raw) - known}")
    p = raw.get("pipeline", {})
    return PipelineConfig(
        DetectorConfig(**raw.get("detector", {})),
        TrackerConfig(**raw.get("tracker", {})),
        IdentityConfig(**raw.get("identity", {})),
        FaceConfig(**raw.get("face", {})),
        **p,
    )


def _runs(frames: list[int]) -> list[tuple[int, int]]:
    out, s, p = [], None, None
    for f in sorted(frames):
        if s is None:
            s = p = f
        elif f == p + 1:
            p = f
        else:
            out.append((s, p))
            s = p = f
    if s is not None:
        out.append((s, p))
    return out


def run_pipeline(
    video: str,
    out_dir: str,
    cfg: PipelineConfig,
    face_stage: FaceStage | None = None,
    verbose: bool = False,
    progress=None,
) -> dict:
    """progress: optional callback(stage: str, fraction: float in 0..1)."""
    report = progress or (lambda stage, frac: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for n in OUTPUT_FILES:  # no stale results
        (out / n).unlink(missing_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    detector = YoloxNanoDetector(cfg.detector)
    tracker = ByteTracker(cfg.tracker)
    ident = IdentityManager(cfg.identity)
    face = face_stage or make_face_stage(cfg.face)

    records: list[list[tuple[int, np.ndarray]]] = []
    t = {"detect": 0.0, "track": 0.0, "face": 0.0, "identity": 0.0}
    n_det = 0
    t_start = time.time()
    f_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f_idx += 1
        t0 = time.perf_counter()
        dets = detector.detect(frame)
        t["detect"] += time.perf_counter() - t0
        n_det += int((dets[:, 4] >= cfg.tracker.high_thresh).sum())
        t0 = time.perf_counter()
        tracks = tracker.update(dets)
        t["track"] += time.perf_counter() - t0
        obs = {}
        t0 = time.perf_counter()
        for tid, box, _ in tracks:
            st = ident.tracks.get(tid)
            unresolved = st is None or st.status != "CONFIRMED"
            obs[tid] = (
                face.extract(frame, box, f_idx)
                if (unresolved and f_idx % cfg.face_interval == 0)
                else None
            )
        t["face"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        ident.process_frame(f_idx, obs)
        t["identity"] += time.perf_counter() - t0
        records.append([(tid, box) for tid, box, _ in tracks])
        if total and f_idx % 4 == 0:
            report(
                "Analysing video (detect, track, faces)", 0.85 * min(1.0, f_idx / total)
            )
    cap.release()
    if f_idx == 0:
        raise RuntimeError("Video has no frames")
    if n_det == 0:
        raise RuntimeError(
            "Detector found no confident person in the entire video; check model/video"
        )
    fps_proc = f_idx / (time.time() - t_start)

    mapping = ident.final_mapping()
    report("Rendering annotated video", 0.86)
    _render(video, out, records, mapping, ident, fps)
    report("Writing report", 0.97)
    summary = _write_outputs(out, records, mapping, ident, f_idx, fps, fps_proc, t)
    report("Done", 1.0)
    if verbose:
        print(
            "timing (s):",
            {k: round(v, 2) for k, v in t.items()},
            f"-> {fps_proc:.1f} FPS",
        )
    return summary


def _label(tid, m):
    wid, st = m.get("worker_id"), m.get("status")
    if st == "CONFIRMED":
        return f"{wid} (T{tid})", (60, 200, 60)
    if st == "PROBABLE":
        return f"{wid}? (T{tid})", (0, 165, 255)
    return f"UNKNOWN (T{tid})", (160, 160, 160)


def _render(video, out: Path, records, mapping, ident, fps):
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(3)), int(cap.get(4))
    raw = out / "annotated_raw.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    first_seen = {}
    for i, recs in enumerate(records, 1):
        ok, frame = cap.read()
        if not ok:
            break
        for tid, box in recs:
            m = mapping[tid]
            text, col = _label(tid, m)
            b = box.astype(int)
            cv2.rectangle(frame, (b[0], b[1]), (b[2], b[3]), col, 3)
            (tw, th), _ = cv2.getTextSize(text, 0, 0.9, 2)
            cv2.rectangle(
                frame,
                (b[0], max(0, b[1] - th - 10)),
                (b[0] + tw + 8, max(0, b[1])),
                col,
                -1,
            )
            cv2.putText(
                frame, text, (b[0] + 4, max(th, b[1] - 6)), 0, 0.9, (0, 0, 0), 2
            )
        # HUD: worker presence at this frame
        live = {
            mapping[tid]["worker_id"]
            for tid, _ in recs
            if mapping[tid]["status"] == "CONFIRMED"
        }
        y = 28
        for wid in ident.gallery.workers:
            cv2.putText(
                frame,
                f"{wid}: {'ACTIVE' if wid in live else 'ABSENT'}",
                (12, y),
                0,
                0.8,
                (60, 200, 60) if wid in live else (80, 80, 255),
                2,
            )
            y += 30
        vw.write(frame)
    cap.release()
    vw.release()
    final = out / "annotated.mp4"
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
    if exe:
        subprocess.run(
            [
                exe,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw),
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(final),
            ],
            check=True,
        )
        raw.unlink()
    else:
        raw.rename(final)
        print(
            "WARNING: ffmpeg/imageio-ffmpeg not found; annotated.mp4 is mp4v and may not play in browsers "
            "(pip install imageio-ffmpeg)."
        )


def _write_outputs(
    out: Path, records, mapping, ident, n_frames, fps, fps_proc, timing
) -> dict:
    with open(out / "events.jsonl", "w", encoding="utf-8") as f:
        for e in ident.events:
            f.write(json.dumps(e) + "\n")
    with open(out / "frames.csv", "w", encoding="utf-8") as f:
        f.write("frame,track_id,worker_id,status\n")
        for i, recs in enumerate(records, 1):
            for tid, _ in recs:
                m = mapping[tid]
                f.write(f"{i},{tid},{m['worker_id'] or ''},{m['status']}\n")
    frames_by_worker: dict[str, list[int]] = {}
    track_frames: dict[int, list[int]] = {}
    for i, recs in enumerate(records, 1):
        for tid, _ in recs:
            track_frames.setdefault(tid, []).append(i)
            m = mapping[tid]
            if m["status"] in ("CONFIRMED", "PROBABLE") and m["worker_id"]:
                frames_by_worker.setdefault(m["worker_id"], []).append(i)
    workers = {}
    for wid, fr in frames_by_worker.items():
        runs = _runs(fr)
        workers[wid] = {
            "frames_visible": len(fr),
            "first_frame": runs[0][0],
            "last_frame": runs[-1][1],
            "presence_runs": runs,
            "absences": [(a[1] + 1, b[0] - 1) for a, b in zip(runs, runs[1:])],
            "track_ids": sorted(t for t, m in mapping.items() if m["worker_id"] == wid),
        }
    summary = {
        "frames": n_frames,
        "fps_video": fps,
        "fps_processing": round(fps_proc, 1),
        "distinct_workers": len(ident.gallery.workers),
        "tracks": {str(k): v[0:1] + v[-1:] for k, v in track_frames.items()},
        "track_status": {str(k): v for k, v in mapping.items()},
        "workers": workers,
        "stage_seconds": {k: round(v, 2) for k, v in timing.items()},
    }
    (out / "summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        )
    )
    _timeline(out, workers, n_frames)
    _report(out, summary, ident.events)
    return summary


def _timeline(out: Path, workers: dict, n_frames: int):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 1.2 + 0.6 * max(1, len(workers))))
    for row, (wid, w) in enumerate(sorted(workers.items())):
        for a, b in w["presence_runs"]:
            ax.barh(row, b - a + 1, left=a, color="#3cc83c", edgecolor="k")
    ax.set_yticks(range(len(workers)))
    ax.set_yticklabels(sorted(workers))
    ax.set_xlim(0, n_frames)
    ax.set_xlabel("frame")
    ax.set_title("Worker presence")
    fig.tight_layout()
    fig.savefig(out / "timeline.png", dpi=120)
    plt.close(fig)


def _report(out: Path, s: dict, events: list[dict]):
    rows = "".join(
        f"<tr><td>{e['frame']}</td><td>{html.escape(e['event'])}</td><td>T{e['track_id']}</td>"
        f"<td>{html.escape(str(e.get('worker_id') or ''))}</td>"
        f"<td>{html.escape(', '.join(f'{k}={v}' for k, v in e.items() if k not in ('frame','event','track_id','worker_id')))}</td></tr>"
        for e in events
    )
    wrows = "".join(
        f"<tr><td>{w}</td><td>{d['first_frame']}-{d['last_frame']}</td><td>{d['frames_visible']}</td>"
        f"<td>{d['presence_runs']}</td><td>{d['absences']}</td><td>{d['track_ids']}</td></tr>"
        for w, d in s["workers"].items()
    )
    (out / "report.html").write_text(
        f"""<!doctype html><meta charset="utf-8"><title>Worker Re-ID report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:24px auto;padding:0 12px}}
table{{border-collapse:collapse;width:100%;margin:8px 0}}td,th{{border:1px solid #ccc;padding:4px 8px;text-align:left}}
video,img{{max-width:100%}}</style>
<h1>Worker Re-Identification report</h1>
<p>{s['frames']} frames &middot; {s['fps_processing']} FPS processing &middot; <b>{s['distinct_workers']}</b> distinct worker(s) &middot; {len(s['tracks'])} track(s)</p>
<video src="annotated.mp4" controls></video>
<h2>Workers</h2><table><tr><th>ID</th><th>Frames</th><th>Visible</th><th>Presence runs</th><th>Absences</th><th>Tracks</th></tr>{wrows}</table>
<h2>Timeline</h2><img src="timeline.png" alt="timeline">
<h2>Events</h2><table><tr><th>Frame</th><th>Event</th><th>Track</th><th>Worker</th><th>Details</th></tr>{rows}</table>""",
        encoding="utf-8",
    )
