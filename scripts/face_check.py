"""One-shot feasibility + calibration check on a real video (run this on YOUR machine with the face models).

  python scripts/face_check.py VIDEO            # real YuNet + SFace
  python scripts/face_check.py VIDEO --oracle   # simulated faces, only tests this script's logic

Prints: how many person-frames yield an accepted face, pose mix, and the cosine similarity between
faces from the first presence segment and the last (the number that decides whether re-ID can work).
"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cv2
from wreid.detector import YoloxNanoDetector
from wreid.evidence import FaceSample, normalize
from wreid.pipeline import load_config


class FakeStage:                                   # only for --oracle (tests the script, not faces)
    def __init__(self):
        r = np.random.default_rng(0); self.base = normalize(r.standard_normal(128)); self.r = r
    def extract(self, frame, box, i):
        n = normalize(self.r.standard_normal(128)); n = normalize(n - (n @ self.base) * self.base)
        return FaceSample(normalize(0.8 * self.base + 0.6 * n), 0.7, "three_quarter", i)


def stats(x):
    x = np.asarray(x); return f"min={x.min():.2f} median={np.median(x):.2f} max={x.max():.2f} (n={x.size})"


ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--oracle", action="store_true")
ap.add_argument("--config", default="configs/default.yaml"); ap.add_argument("--step", type=int, default=2)
a = ap.parse_args()
cfg = load_config(a.config)
det = YoloxNanoDetector(cfg.detector)
if a.oracle:
    stage = FakeStage()
else:
    from wreid.face import make_face_stage
    stage = make_face_stage(cfg.face)           # raises with a clear message if a model is missing

cap = cv2.VideoCapture(a.video); present = []; samples = {}; poses = {}; n = 0
while True:
    ok, fr = cap.read()
    if not ok: break
    n += 1
    d = det.detect(fr); d = d[d[:, 4] >= cfg.tracker.high_thresh]
    if len(d) == 0: continue
    present.append(n)
    if n % a.step == 0:
        best = d[np.argmax((d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]))]
        s = stage.extract(fr, best[:4], n)
        if s is not None:
            samples[n] = s; poses[s.pose] = poses.get(s.pose, 0) + 1
cap.release()
if not present: sys.exit("NO PERSON detected in the whole video: detector problem.")

# presence segments = runs separated by >= 20 empty frames
segs, start, prev = [], present[0], present[0]
for f in present[1:]:
    if f - prev >= 20: segs.append((start, prev)); start = f
    prev = f
segs.append((start, prev))
considered = [f for f in present if f % a.step == 0]
print(f"\nframes={n} person-frames={len(present)} segments={segs}")
print(f"face accepted in {len(samples)}/{len(considered)} sampled person-frames "
      f"({100 * len(samples) / max(1, len(considered)):.0f}%)  poses={poses}")
print("accepted per segment:", [sum(1 for f in samples if a0 <= f <= b0) for a0, b0 in segs])
if len(segs) < 2 or any(sum(1 for f in samples if a0 <= f <= b0) < 3 for a0, b0 in (segs[0], segs[-1])):
    sys.exit("\nVERDICT: NOT ENOUGH faces in the first/last segment to judge re-ID. Lower face.min_face_px / "
             "detect_score / min_blur_var in configs/default.yaml and re-run, or the video's faces are unusable.")
E = lambda seg: np.stack([samples[f].embedding for f in samples if seg[0] <= f <= seg[1]])
early, late = E(segs[0]), E(segs[-1])
ee = early @ early.T; ll = late @ late.T; el = early @ late.T
iu = lambda m: m[np.triu_indices_from(m, 1)]
print("\ncosine similarity (same person):")
print(" within first segment :", stats(iu(ee)))
print(" within last segment  :", stats(iu(ll)))
print(" first vs LAST segment:", stats(el.ravel()), "  <-- the re-ID number")
med = float(np.median(el)); acc, rej = cfg.identity.accept_thr, cfg.identity.reject_thr
print(f"\nthresholds: accept={acc} reject={rej}")
if med >= acc: v = "GOOD: returning worker should be CONFIRMED (same ID)."
elif med >= rej: v = "BORDERLINE: expect 'probable W-01' labels, not confirmed. Consider lowering accept_thr toward ~0.36 (SFace's documented same-person threshold) or trying ArcFace."
else: v = "BAD: same-person similarity is below reject_thr. Face matching will not work on this footage with SFace; try ArcFace or better footage."
print("VERDICT:", v)
