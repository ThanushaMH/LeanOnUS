"""Integration check with SIMULATED faces (no face models needed).
Real detector + real ByteTrack on the real video; face embeddings are synthetic, keyed to
the known timeline of gemini_generated_video_4e468f91.mp4. Validates plumbing + identity logic,
NOT real face recognition."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wreid.evidence import FaceSample, normalize
from wreid.pipeline import load_config, run_pipeline

mode = sys.argv[2] if len(sys.argv) > 2 else "easy"
rng = np.random.default_rng(0)
base = normalize(rng.standard_normal(128))
bias = normalize(rng.standard_normal(128)); bias = normalize(bias - (bias @ base) * base)

class Oracle:
    def extract(self, frame, box, i):
        if 1 <= i <= 109:
            a, pose, q = 0.85, "three_quarter", 0.7
        elif 179 <= i <= 240:
            a, pose, q = (0.80, "three_quarter", 0.7) if mode == "easy" else (0.40, "profile", 0.4)
        else:
            return None
        noise = normalize(rng.standard_normal(128)); noise = normalize(noise - (noise @ base) * base)
        d = bias if (mode == "hard" and i >= 179) else noise
        return FaceSample(normalize(a * base + np.sqrt(1 - a * a) * d), q, pose, i)

s = run_pipeline(sys.argv[1], f"outputs_{mode}", load_config("configs/default.yaml"), face_stage=Oracle(), verbose=True)
print("workers:", s["distinct_workers"], {k: (v["presence_runs"], v["track_ids"]) for k, v in s["workers"].items()})
print("track_status:", {k: (v["status"], v["worker_id"]) for k, v in s["track_status"].items()})
