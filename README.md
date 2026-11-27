# Worker Re-Identification Across Absence (face-based)

Fixed-camera factory video: a worker is visible, leaves the frame and re-enters later. The system

1. **detects** the person in every frame (YOLOX-Nano),
2. **tracks** them while visible (ByteTrack -> `track_id`),
3. **re-identifies** them after re-entry with the **same** `worker_id` (face recognition), and gives a different person a new one.

Workers wear identical uniforms, so identity comes from the **face**, never from clothing.

## How it works

```
video -> YOLOX-Nano (persons) -> ByteTrack (track_id)
      -> for tracks without a confirmed identity: head crop -> YuNet face detector
         -> quality gates -> SFace (or ArcFace) embedding -> per-track evidence buffer
      -> IdentityManager: gallery match + constraints -> worker_id
      -> 2nd pass renders FINAL identities (earlier frames are relabelled retroactively)
```

Identity rules (`src/wreid/identity.py`):

- A track is decided from a **template** (quality-weighted mean of its best face embeddings), not frame by frame.
- **CONFIRMED** to a known worker if `best >= accept_thr` and leads the runner-up by `margin`.
- A **new worker** needs positive evidence of a different person: all known workers score `< reject_thr` with at least
  `new_min_samples` samples (including `new_min_non_profile` non-profile faces), or every known worker is already on screen
  elsewhere (cannot-link). *Absence of evidence never creates a new worker.*
- Otherwise the track stays `PENDING`. If exactly one worker is absent and exactly one unresolved track is visible, it is
  labelled **probable** (`W-01?`, orange) until evidence arrives.
- Two simultaneously visible confirmed tracks never share a worker (cannot-link).
- If 3 of the last 4 face samples disagree with a track's template (`split_thr`), the track's evidence segment is split
  (guards against tracker ID swaps).
- A track with no usable face stays `UNKNOWN`; the system never guesses.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest -q
```

### Models

`models/yolox_nano.onnx` is included. Face models (OpenCV Zoo, stored with Git-LFS) must be placed in `models/`:

- `face_detection_yunet_2023mar.onnx` (a few hundred KB)
- `face_recognition_sface_2021dec.onnx` (about 37 MB)

A file of only ~130 bytes is an LFS *pointer*, not the model; the code refuses to load it and says so.
Optional backup embedder: ArcFace `w600k_mbf.onnx` (insightface `buffalo_s`, **non-commercial licence**), then set
`face.embedder: arcface` in `configs/default.yaml` and recalibrate thresholds.

## Usage

```powershell
# 1. Can re-ID work on this footage? (faces detected? how similar are early vs late faces?)
python scripts\face_check.py path\to\video.mp4

# 2. Full run -> outputs\
python -m wreid.cli --video path\to\video.mp4 --out outputs --verbose

# 3. Evaluate against ground truth intervals
python scripts\evaluate.py --frames outputs\frames.csv --gt data\ground_truth_gemini.csv
```

Ground truth CSV: `start_frame,end_frame,worker_id` (1-based frames; one person may have several intervals).

### Outputs (`outputs/`, cleared at the start of every run)

| File | Content |
|---|---|
| `annotated.mp4` | H.264 video; `W-01 (T2)` confirmed (green), `W-01? (T2)` probable (orange), `UNKNOWN` (grey), HUD with ACTIVE/ABSENT |
| `events.jsonl` | `ENTER`, `EXIT`, `NEW_PERSON`, `REIDENTIFIED` (with absence frames and similarity), `SEGMENT_SPLIT` |
| `frames.csv` | per frame: track, final worker, status |
| `summary.json` | per worker: presence runs, absences, tracks; FPS; per-stage timing |
| `timeline.png`, `report.html` | presence timeline and a self-contained report (open by double-click, no server) |

## Tuning (`configs/default.yaml`)

| Key | Meaning |
|---|---|
| `identity.accept_thr` (0.45) | similarity needed to confirm a known worker. SFace's documented same-person threshold is about 0.363; **calibrate with `face_check.py`** |
| `identity.reject_thr` (0.30) | below this a face counts as a different person |
| `identity.margin` (0.08) | required lead over the second-best worker |
| `identity.split_thr` (0.20) | sample-vs-template similarity below which a sample "disagrees" |
| `identity.min_samples` / `new_min_samples` | samples needed to confirm / to create a new worker |
| `face.min_face_px`, `face.detect_score`, `face.min_blur_var` | face quality gates; lower them if too few faces are accepted |
| `tracker.max_age` (30) | frames a lost track is kept; longer absences are handled by the face gallery |
| `detector.score_threshold` (0.10) | low on purpose: ByteTrack uses low-score boxes in its second association stage |

## Verification status

Verified (development sandbox, `gemini_generated_video_4e468f91.mp4`, 1280x720, 24 fps, 240 frames):

- YOLOX-Nano detects the worker at ~0.9 confidence in present frames; ~10 FPS detection on CPU.
- ByteTrack: `T1` = frames 1-109, `T2` = frames 179-240, no ghost tracks during the absence.
- `pytest`: 16 tests pass (11 identity scenarios incl. long absence, different person, simultaneous workers, tracker
  fragments, no-face tracks, noisy samples, ID swaps, ambiguous matches; evaluator; ArcFace alignment).
- Pipeline with **simulated** faces (`scripts/oracle_demo.py`): one worker, `REIDENTIFIED` at frame 186 after a 76-frame
  absence. With a hard simulated case (similarity between the thresholds) the returning track is `PROBABLE W-01`, never `W-02`.

**Not verified in development:** the real YuNet/SFace/ArcFace stage (`src/wreid/face.py`) - the face models could not be
downloaded there. Run `scripts/face_check.py` and the full pipeline on your machine and record the numbers below.

### Results on real faces (fill in after running)

| Measure | Value |
|---|---|
| Faces accepted (% of sampled person-frames) | |
| Similarity first vs last segment (min / median / max) | |
| Distinct worker IDs / real people | |
| Returning track status (CONFIRMED / PROBABLE / UNKNOWN) | |
| Processing FPS | |

## Known limitations

- Faces must be visible. Back-turned workers or a face covered by a mask, helmet visor or heavy PPE cannot be recognised;
  the system answers `UNKNOWN` or `probable` instead of guessing.
- Strong pose (profile, looking down), cap shadows and glasses lower embedding similarity; expect `probable` labels in that case.
- Look-alikes can score near `accept_thr`; the margin rule keeps ambiguous matches `PENDING`.
- A camera that drifts is fine (no absolute-position cues are used), but very small or distant faces (< ~40 px) are rejected.
- Ground-truth evaluation assumes one person per GT frame.


<img width="1366" height="768" alt="Screenshot (14)" src="https://github.com/user-attachments/assets/d77c14a7-874b-4d60-a2a5-d560b33c5436" />
<img width="1366" height="768" alt="Screenshot (15)" src="https://github.com/user-attachments/assets/6ef2bc0b-0949-4d56-95c9-76cc6babbef7" />
<img width="1366" height="768" alt="Screenshot (16)" src="https://github.com/user-attachments/assets/1919da3b-6d47-4b74-b7b4-a77b425d3f55" />
<img width="1366" height="768" alt="Screenshot (17)" src="https://github.com/user-attachments/assets/d258e85e-ecf7-479b-af04-eaf6290bd955" />
