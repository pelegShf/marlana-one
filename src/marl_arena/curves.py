"""Training curve schema, reusable logger, and sample-efficiency metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


class CurvePoint(BaseModel):
    """Single point on a training sample-efficiency curve."""

    step: int = Field(..., ge=0)
    return_mean: float
    return_std: float = 0.0


class TrainingCurve(BaseModel):
    """Validated training curve (Return vs. Environment Steps)."""

    points: list[CurvePoint] = Field(default_factory=list)
    verified: bool = False  # True only when recorded by a Track 2 env server

    def sorted_points(self) -> list[CurvePoint]:
        return sorted(self.points, key=lambda p: p.step)

    @property
    def max_step(self) -> int:
        if not self.points:
            return 0
        return max(p.step for p in self.points)

    @property
    def auc(self) -> float | None:
        """Mean return over the training horizon (trapezoidal area / total steps)."""
        pts = self.sorted_points()
        if len(pts) < 2:
            return pts[0].return_mean if len(pts) == 1 else None
        steps = np.array([p.step for p in pts], dtype=np.float64)
        vals = np.array([p.return_mean for p in pts], dtype=np.float64)
        span = steps[-1] - steps[0]
        if span <= 0:
            return float(np.mean(vals))
        area = float(np.trapezoid(vals, steps))
        return area / float(span)

    def to_public_dict(self) -> dict[str, Any]:
        pts = self.sorted_points()
        auc_val = self.auc
        return {
            "verified": self.verified,
            "max_step": self.max_step,
            "auc": round(auc_val, 3) if auc_val is not None else None,
            "points": [
                {
                    "step": p.step,
                    "return_mean": round(p.return_mean, 3),
                    "return_std": round(p.return_std, 3),
                }
                for p in pts
            ],
        }


class TrainingCurveLogger:
    """Drop-in helper for any training script to log sample-efficiency curves."""

    def __init__(self, verified: bool = False) -> None:
        self._points: list[CurvePoint] = []
        self._verified = verified

    def log(self, step: int, return_mean: float, return_std: float = 0.0) -> None:
        self._points.append(
            CurvePoint(
                step=int(step),
                return_mean=float(return_mean),
                return_std=float(return_std),
            )
        )

    def to_curve(self) -> TrainingCurve:
        return TrainingCurve(points=list(self._points), verified=self._verified)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_curve().model_dump_json(indent=2), encoding="utf-8")
        return path


def load_training_curve(path: Path) -> TrainingCurve:
    """Load a training curve from JSON or CSV (columns: step, return_mean, [return_std])."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return TrainingCurve(points=[CurvePoint.model_validate(p) for p in raw])
        return TrainingCurve.model_validate(raw)
    if suffix == ".csv":
        points: list[CurvePoint] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                points.append(
                    CurvePoint(
                        step=int(float(row["step"])),
                        return_mean=float(row["return_mean"]),
                        return_std=float(row.get("return_std", 0.0) or 0.0),
                    )
                )
        return TrainingCurve(points=points)
    raise ValueError(f"Unsupported training curve format: {path.suffix} (use .json or .csv)")
