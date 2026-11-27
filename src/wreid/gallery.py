"""Gallery of known workers (face templates + presence state)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Worker:
    worker_id: str
    templates: list[np.ndarray] = field(default_factory=list)
    status: str = "ACTIVE"            # ACTIVE | ABSENT
    last_seen: int = 0
    absent_since: int | None = None
    last_template_frame: int = -10**9

    def score(self, template: np.ndarray) -> float:
        return float(max(float(t @ template) for t in self.templates))


class Gallery:
    def __init__(self, max_templates: int = 12, diversity_cos: float = 0.9):
        self.max_templates, self.diversity_cos = max_templates, diversity_cos
        self.workers: dict[str, Worker] = {}
        self._n = 0

    def create(self, template: np.ndarray, frame: int) -> Worker:
        self._n += 1
        w = Worker(worker_id=f"W-{self._n:02d}", templates=[template], last_seen=frame,
                   last_template_frame=frame)
        self.workers[w.worker_id] = w
        return w

    def add_template(self, w: Worker, template: np.ndarray, frame: int) -> bool:
        if w.templates and w.score(template) >= self.diversity_cos:
            return False                                   # redundant
        if len(w.templates) >= self.max_templates:
            del w.templates[1]                             # keep the first (anchor), drop oldest other
        w.templates.append(template)
        w.last_template_frame = frame
        return True
