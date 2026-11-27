"""Per-track face evidence: top-K quality-weighted samples forming a template."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NON_PROFILE = ("frontal", "three_quarter")


@dataclass(eq=False)  # identity comparison only: embeddings are numpy arrays
class FaceSample:
    embedding: np.ndarray  # L2-normalised
    quality: float  # > 0, already includes pose weight
    pose: str  # frontal | three_quarter | profile
    frame: int


def normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero-norm embedding")
    return v / n


@dataclass
class EvidenceBuffer:
    top_k: int = 10
    samples: list[FaceSample] = field(default_factory=list)
    recent: list[bool] = field(
        default_factory=list
    )  # last outcomes: True = disagreed with template
    held: list[FaceSample] = field(
        default_factory=list
    )  # disagreeing samples, kept out of the template

    def add(self, s: FaceSample) -> None:
        self.samples.append(s)
        if len(self.samples) > self.top_k:
            # drop the lowest-quality sample (by index: never compare numpy arrays with ==)
            del self.samples[
                min(range(len(self.samples)), key=lambda i: self.samples[i].quality)
            ]

    def __len__(self) -> int:
        return len(self.samples)

    def non_profile_count(self) -> int:
        return sum(1 for s in self.samples if s.pose in NON_PROFILE)

    def template(self) -> np.ndarray | None:
        if not self.samples:
            return None
        w = np.array([s.quality for s in self.samples], dtype=np.float64)
        e = np.stack([s.embedding for s in self.samples]).astype(np.float64)
        return normalize((w[:, None] * e).sum(0))

    def check(
        self, s: FaceSample, split_thr: float, window: int = 4, need: int = 3
    ) -> bool:
        """Compare s with the current template. Disagreeing samples are held out of the template.
        Returns True when `need` of the last `window` samples disagree (segment contaminated).
        """
        tpl = self.template()
        bad = tpl is not None and float(tpl @ s.embedding) < split_thr
        self.recent = (self.recent + [bad])[-window:]
        if bad:
            self.held = (self.held + [s])[-window:]
            return sum(self.recent) >= need
        self.held.clear()
        return False

    def reset_to_held(self) -> None:
        """Start a fresh segment seeded with the disagreeing samples."""
        seed = list(self.held)
        self.samples.clear()
        self.recent.clear()
        self.held.clear()
        for x in seed:
            self.add(x)

    def clear(self) -> None:
        self.samples.clear()
        self.recent.clear()
        self.held.clear()
