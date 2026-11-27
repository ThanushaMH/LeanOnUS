"""Deterministic simulation tests for the identity logic (no models, no video)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wreid.evidence import FaceSample, normalize  # noqa: E402
from wreid.identity import IdentityConfig, IdentityManager  # noqa: E402

DIM = 128


def person(seed: int) -> np.ndarray:
    return normalize(np.random.default_rng(seed).standard_normal(DIM))


def sample(base, a, frame, pose="frontal", q=1.0, bias_seed=None, jitter=0.02):
    """Embedding with cosine ~= a to `base`. A fixed bias_seed gives a systematic (pose-like) offset."""
    rng = np.random.default_rng(
        [1000 + frame, int(abs(base[0]) * 1e9)]
    )  # independent noise per person
    d = (
        np.random.default_rng(bias_seed).standard_normal(DIM)
        if bias_seed is not None
        else rng.standard_normal(DIM)
    )
    d = d - (d @ base) * base
    d = normalize(d)
    v = (
        a * base
        + np.sqrt(1 - a * a) * d
        + jitter * rng.standard_normal(DIM) / np.sqrt(DIM)
    )
    return FaceSample(normalize(v), q, pose, frame)


def run(mgr, start, end, tracks):
    """tracks: {tid: callable(frame)->FaceSample|None}"""
    for f in range(start, end):
        mgr.process_frame(f, {tid: fn(f) for tid, fn in tracks.items()})


def kinds(mgr, kind):
    return [e for e in mgr.events if e["event"] == kind]


A, B = person(1), person(2)


def test_return_after_long_absence_same_id():
    m = IdentityManager()
    run(m, 0, 30, {1: lambda f: sample(A, 0.9, f)})
    run(m, 30, 100, {})  # long absence (>> tracker max_age)
    run(m, 100, 130, {7: lambda f: sample(A, 0.85, f, "three_quarter")})
    fm = m.final_mapping()
    assert fm[1]["worker_id"] == fm[7]["worker_id"] == "W-01"
    re = kinds(m, "REIDENTIFIED")
    assert len(re) == 1 and re[0]["track_id"] == 7 and re[0]["absence_frames"] >= 60
    assert len(kinds(m, "NEW_PERSON")) == 1


def test_profile_return_between_thresholds_never_creates_new_worker():
    m = IdentityManager()
    run(m, 0, 30, {1: lambda f: sample(A, 0.9, f)})
    run(m, 30, 80, {})
    # systematic profile offset: template similarity lands between reject (0.30) and accept (0.45)
    run(m, 80, 140, {5: lambda f: sample(A, 0.40, f, "profile", q=0.4, bias_seed=99)})
    fm = m.final_mapping()
    assert len(m.gallery.workers) == 1
    assert fm[5]["status"] == "PROBABLE" and fm[5]["worker_id"] == "W-01"
    assert (
        not kinds(m, "REIDENTIFIED")
        or kinds(m, "REIDENTIFIED")[0]["worker_id"] == "W-01"
    )


def test_different_person_gets_new_id():
    m = IdentityManager()
    run(m, 0, 30, {1: lambda f: sample(A, 0.9, f)})
    run(m, 30, 80, {})
    run(m, 80, 120, {4: lambda f: sample(B, 0.9, f)})
    fm = m.final_mapping()
    assert fm[1]["worker_id"] == "W-01" and fm[4]["worker_id"] == "W-02"
    assert len(kinds(m, "NEW_PERSON")) == 2


def test_two_simultaneous_workers_never_share_id():
    m = IdentityManager()
    run(m, 0, 40, {1: lambda f: sample(A, 0.9, f), 2: lambda f: sample(B, 0.9, f)})
    fm = m.final_mapping()
    assert {fm[1]["worker_id"], fm[2]["worker_id"]} == {"W-01", "W-02"}


def test_cannot_link_blocks_second_track_even_if_it_looks_like_worker():
    m = IdentityManager()
    run(m, 0, 30, {1: lambda f: sample(A, 0.9, f)})
    # track 2 appears while track 1 is still on screen and resembles A: must not become W-01
    run(m, 30, 60, {1: lambda f: sample(A, 0.9, f), 2: lambda f: sample(A, 0.8, f)})
    fm = m.final_mapping()
    assert fm[1]["worker_id"] == "W-01" and fm[2]["worker_id"] != "W-01"


def test_tracker_fragment_same_worker():
    m = IdentityManager()
    run(m, 0, 30, {1: lambda f: sample(A, 0.9, f)})
    run(m, 30, 33, {})  # 3-frame dropout, tracker issues new id
    run(m, 33, 70, {2: lambda f: sample(A, 0.88, f)})
    fm = m.final_mapping()
    assert fm[1]["worker_id"] == fm[2]["worker_id"] == "W-01"
    assert len(m.gallery.workers) == 1


def test_track_without_face_is_not_a_new_worker():
    m = IdentityManager()
    run(m, 0, 30, {1: lambda f: sample(A, 0.9, f)})
    run(m, 30, 60, {})
    run(m, 60, 90, {3: lambda f: None})  # back to camera, never a face
    fm = m.final_mapping()
    assert len(m.gallery.workers) == 1
    assert fm[3]["status"] in ("PROBABLE", "UNKNOWN") and fm[3]["worker_id"] in (
        None,
        "W-01",
    )


def test_two_absent_workers_no_face_stays_unknown():
    m = IdentityManager()
    run(m, 0, 30, {1: lambda f: sample(A, 0.9, f), 2: lambda f: sample(B, 0.9, f)})
    run(m, 30, 60, {})
    run(m, 60, 80, {3: lambda f: None})
    assert m.final_mapping()[3]["status"] in (
        "UNKNOWN",
        "PENDING",
    )  # ambiguous -> no guess


def test_single_noisy_sample_does_not_flip_confirmed_track():
    m = IdentityManager()
    run(m, 0, 30, {1: lambda f: sample(A, 0.9, f)})
    m.process_frame(30, {1: sample(B, 0.9, 30)})  # one outlier face
    run(m, 31, 50, {1: lambda f: sample(A, 0.9, f)})
    assert m.final_mapping()[1]["worker_id"] == "W-01" and not kinds(m, "SEGMENT_SPLIT")


def test_id_swap_contamination_splits_segment():
    m = IdentityManager()
    run(m, 0, 30, {1: lambda f: sample(A, 0.9, f), 2: lambda f: sample(B, 0.9, f)})
    # tracker swaps people: track 1 now carries B's face, track 2 carries A's
    run(m, 30, 40, {1: lambda f: sample(B, 0.9, f), 2: lambda f: sample(A, 0.9, f)})
    fm = m.final_mapping()
    assert kinds(m, "SEGMENT_SPLIT")
    assert fm[1]["worker_id"] == "W-02" and fm[2]["worker_id"] == "W-01"


def test_margin_prevents_ambiguous_merge():
    m = IdentityManager()
    C = normalize(A + 0.05 * person(5))  # near-duplicate of A
    run(m, 0, 30, {1: lambda f: sample(A, 0.9, f)})
    run(m, 30, 60, {})
    run(m, 60, 90, {2: lambda f: sample(person(8), 0.9, f)})  # unrelated worker W-02
    # forge a second gallery worker that is nearly identical to W-01
    m.gallery.workers["W-02"].templates = [C]
    run(m, 90, 130, {})
    run(m, 130, 170, {9: lambda f: sample(A, 0.9, f)})
    fm = m.final_mapping()
    assert (
        fm[9]["status"] != "CONFIRMED"
    )  # ambiguous between W-01 and W-02: do not guess


def test_buffer_overflow_with_varying_quality_does_not_crash():
    """Regression: real runs have varying quality; evicting the worst sample must not compare arrays."""
    m = IdentityManager()
    rng = np.random.default_rng(3)
    run(m, 0, 60, {1: lambda f: sample(A, 0.9, f, q=float(rng.uniform(0.1, 1.0)))})
    assert (
        m.final_mapping()[1]["worker_id"] == "W-01"
        and len(m.tracks[1].buffer) == m.cfg.top_k
    )
