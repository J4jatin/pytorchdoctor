"""MetricsStore - thread-safe store for training metrics."""

from __future__ import annotations
import json, os, threading, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class StepMetrics:
    step: int
    epoch: int
    loss: float
    grad_norm: float
    grad_max: float
    memory_mb: float
    dead_neuron_pct: float
    layer_grad_norms: dict
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


class MetricsStore:
    DEFAULT_PATH = Path("pytorchdoctor_metrics") / "metrics.json"

    def __init__(self, path=None):
        self._path = Path(path) if path else self.DEFAULT_PATH
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._steps: list[StepMetrics] = []
        self._flush()

    def record(self, metrics: StepMetrics) -> None:
        with self._lock:
            self._steps.append(metrics)
            self._flush()

    def clear(self) -> None:
        with self._lock:
            self._steps = []
            self._flush()

    def latest(self) -> Optional[StepMetrics]:
        with self._lock:
            return self._steps[-1] if self._steps else None

    def all_steps(self) -> list[StepMetrics]:
        with self._lock:
            return list(self._steps)

    def losses(self) -> list[float]:
        with self._lock:
            return [s.loss for s in self._steps]

    def grad_norms(self) -> list[float]:
        with self._lock:
            return [s.grad_norm for s in self._steps]

    def __len__(self) -> int:
        with self._lock:
            return len(self._steps)

    def _flush(self) -> None:
        payload = {"steps": [s.to_dict() for s in self._steps], "updated_at": time.time()}
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(self._path)

    @classmethod
    def load_from_file(cls, path) -> "MetricsStore":
        p = Path(path)
        store = cls.__new__(cls)
        store._path = p
        store._lock = __import__("threading").Lock()
        store._steps = []
        if p.exists():
            data = json.loads(p.read_text())
            store._steps = [StepMetrics(**s) for s in data.get("steps", [])]
        return store
