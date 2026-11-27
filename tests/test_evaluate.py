import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate import evaluate  # noqa: E402


def write(tmp, name, header, rows):
    p = tmp / name
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    return p


def frames(tmp, spec):
    rows = [(f, tid, wid, st) for (a, b, tid, wid, st) in spec for f in range(a, b + 1)]
    return write(tmp, "frames.csv", ["frame", "track_id", "worker_id", "status"], rows)


GT = [(1, 10, "A"), (21, 30, "A")]


def test_perfect_reid(tmp_path):
    f = frames(tmp_path, [(1, 10, 1, "W-01", "CONFIRMED"), (21, 30, 2, "W-01", "CONFIRMED")])
    g = write(tmp_path, "gt.csv", ["start_frame", "end_frame", "worker_id"], GT)
    r = evaluate(f, g)
    assert r["predicted_worker_ids"] == 1 and r["reid_accuracy"] == 1.0 and r["extra_ids_false_new"] == 0
    assert r["frames_correct_confirmed"] == 20 and r["id_switches"] == 0


def test_false_new_id_detected(tmp_path):
    f = frames(tmp_path, [(1, 10, 1, "W-01", "CONFIRMED"), (21, 30, 2, "W-02", "CONFIRMED")])
    g = write(tmp_path, "gt.csv", ["start_frame", "end_frame", "worker_id"], GT)
    r = evaluate(f, g)
    assert r["reid_accuracy"] == 0.0 and r["extra_ids_false_new"] == 1 and r["id_switches"] == 1


def test_probable_is_not_counted_as_confirmed(tmp_path):
    f = frames(tmp_path, [(1, 10, 1, "W-01", "CONFIRMED"), (21, 30, 2, "W-01", "PROBABLE")])
    g = write(tmp_path, "gt.csv", ["start_frame", "end_frame", "worker_id"], GT)
    r = evaluate(f, g)
    assert r["frames_correct_probable_only"] == 10 and r["frames_correct_confirmed"] == 10
    assert r["reid_accuracy"] == 1.0 and r["frames_wrong_id"] == 0


def test_two_people_merged(tmp_path):
    gt = write(tmp_path, "gt.csv", ["start_frame", "end_frame", "worker_id"], [(1, 10, "A"), (11, 20, "B")])
    f = frames(tmp_path, [(1, 20, 1, "W-01", "CONFIRMED")])
    r = evaluate(f, gt)
    assert r["people_merged"] == 1
