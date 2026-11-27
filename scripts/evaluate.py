"""Evaluate identity results against ground-truth frame intervals.

  python scripts/evaluate.py --frames outputs/frames.csv --gt data/ground_truth_gemini.csv

Ground truth CSV: start_frame,end_frame,worker_id   (frames are 1-based, like frames.csv)
A person may have several intervals (before/after an absence). Labels in the GT are arbitrary
person names; only their equality matters. Assumes one person per GT frame (majority label is used
when several tracks are present).
"""
import argparse, csv, json
from collections import Counter, defaultdict


def load_gt(path):
    gt = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            gt[r["worker_id"]].append((int(r["start_frame"]), int(r["end_frame"])))
    return gt


def load_frames(path):
    by_frame = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            by_frame[int(r["frame"])].append((r["worker_id"], r["status"]))
    return by_frame


def label(entries):
    """Label of a frame: confirmed worker id, 'W-xx?' for probable, UNKNOWN, or MISSED (no track)."""
    if not entries:
        return "MISSED"
    conf = [w for w, s in entries if s == "CONFIRMED" and w]
    if conf:
        return Counter(conf).most_common(1)[0][0]
    prob = [w for w, s in entries if s == "PROBABLE" and w]
    if prob:
        return Counter(prob).most_common(1)[0][0] + "?"
    return "UNKNOWN"


def evaluate(frames_csv, gt_csv):
    gt, frames = load_gt(gt_csv), load_frames(frames_csv)
    per_person, assigned = {}, {}
    total_frames = confirmed_ok = probable_ok = unknown = missed = wrong = switches = 0
    for person, intervals in gt.items():
        labels_by_interval, seq = [], []
        for a, b in intervals:
            labs = [label(frames.get(f)) for f in range(a, b + 1)]
            seq += [l for l in labs if l not in ("MISSED", "UNKNOWN")]
            counts = Counter(l for l in labs if l not in ("MISSED", "UNKNOWN"))
            labels_by_interval.append(counts.most_common(1)[0][0] if counts else "UNKNOWN")
        main = Counter(l.rstrip("?") for l in seq).most_common(1)
        main_id = main[0][0] if main else None
        for a, b in intervals:
            for f in range(a, b + 1):
                total_frames += 1
                l = label(frames.get(f))
                if l == "MISSED": missed += 1
                elif l == "UNKNOWN": unknown += 1
                elif l == main_id: confirmed_ok += 1
                elif l == (main_id or "") + "?": probable_ok += 1
                else: wrong += 1
        base = [l.rstrip("?") for l in seq]
        switches += sum(1 for x, y in zip(base, base[1:]) if x != y)
        same_id = len({l.rstrip("?") for l in labels_by_interval}) == 1 and labels_by_interval[0] != "UNKNOWN"
        per_person[person] = {"intervals": intervals, "interval_labels": labels_by_interval,
                              "predicted_id": main_id, "same_id_across_intervals": same_id}
        assigned[person] = main_id
    ids = [i for i in assigned.values() if i]
    merged = len(ids) - len(set(ids))                          # two real people sharing one predicted ID
    predicted_ids = {r[0] for rows in frames.values() for r in rows if r[0]}
    result = {
        "real_people": len(gt), "predicted_worker_ids": len(predicted_ids),
        "extra_ids_false_new": max(0, len(predicted_ids) - len(gt)),
        "people_merged": merged, "id_switches": switches,
        "reid_accuracy": sum(p["same_id_across_intervals"] for p in per_person.values()) / len(gt),
        "gt_frames": total_frames,
        "frames_correct_confirmed": confirmed_ok, "frames_correct_probable_only": probable_ok,
        "frames_unknown": unknown, "frames_missed": missed, "frames_wrong_id": wrong,
        "per_person": per_person,
    }
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--frames", default="outputs/frames.csv")
    ap.add_argument("--gt", required=True); a = ap.parse_args()
    print(json.dumps(evaluate(a.frames, a.gt), indent=2))
