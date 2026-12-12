"""Local submission metadata schema and JSON run store."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from marl_arena.curves import TrainingCurve
from marl_arena.evaluator import EvalResult


PrivilegedObs = Literal["none", "other_agents_obs", "global_state", "sim_internals"]
PrivilegedReward = Literal["local", "centralized", "shaped_oracle"]
CriticType = Literal["none", "independent", "centralized_asym_ac", "value_mixing"]
CommunicationType = Literal["none", "local", "full"]
RegimeType = Literal["on_policy", "off_policy", "model_based"]
TuningMode = Literal["fixed_suite", "per_env"]


class SubmissionMeta(BaseModel):
    """Submission metadata; execution-time fields are auto-detected from ONNX."""

    method_name: str = Field(..., min_length=1, max_length=100)
    info_class: Literal["DTDE", "IL", "CTDE", "CTCE"] | None = None
    model_based: bool = False
    parameter_sharing: bool | None = None
    declared_training_steps: int | None = Field(default=None, ge=0)
    # Orthogonal MARL protocol axes for spotting research openings (training-time optional)
    privileged_obs: PrivilegedObs | None = None
    privileged_reward: PrivilegedReward | None = None
    critic_type: CriticType | None = None
    communication: CommunicationType | None = None
    regime: RegimeType | None = None
    tuning_mode: TuningMode | None = None
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    code_link: str = ""
    training_logs_link: str = ""
    track: Literal["track1", "track2"] = "track1"
    notes: str = ""


class StoredRun(BaseModel):
    """Persisted record of one evaluated submission."""

    run_id: str
    created_at: str
    meta: SubmissionMeta
    evaluation: dict[str, Any]
    training_curve: dict[str, Any] | None = None
    video_relpath: str | None = None
    checkpoint_relpath: str | None = None


def load_meta(path: Path) -> SubmissionMeta:
    """Load and validate submission metadata from a YAML or JSON file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Metadata file {path} must be a YAML/JSON mapping")
    return SubmissionMeta.model_validate(raw)


def generate_run_id(task_id: str) -> str:
    return f"{task_id}_{uuid.uuid4().hex[:8]}"


class LocalRunStore:
    """Simple local filesystem store for evaluated runs."""

    def __init__(self, root: Path = Path("data/runs")) -> None:
        self.root = root

    def save(
        self,
        meta: SubmissionMeta,
        eval_result: EvalResult,
        *,
        run_id: str | None = None,
        training_curve: TrainingCurve | None = None,
        video_relpath: str | None = None,
        checkpoint_relpath: str | None = None,
    ) -> StoredRun:
        self.root.mkdir(parents=True, exist_ok=True)
        rid = run_id or generate_run_id(eval_result.task_id)

        # Auto-detect execution-time ground truth from ONNX & training_curve
        updates: dict[str, Any] = {}
        if eval_result.copies:
            updates["parameter_sharing"] = any(c.is_shared for c in eval_result.copies)
        elif meta.parameter_sharing is None:
            updates["parameter_sharing"] = False

        if meta.communication is None:
            # ONNX contract currently provides local obs only (no message tensors)
            updates["communication"] = "none"

        if meta.declared_training_steps is None or (
            meta.declared_training_steps == 0
            and training_curve is not None
            and training_curve.max_step > 0
        ):
            updates["declared_training_steps"] = (
                int(training_curve.max_step) if training_curve is not None else 0
            )

        if meta.info_class is None:
            if (
                meta.privileged_obs in ("other_agents_obs", "global_state", "sim_internals")
                or meta.critic_type in ("centralized_asym_ac", "value_mixing")
            ):
                updates["info_class"] = "CTDE"
            else:
                updates["info_class"] = "DTDE"
        elif meta.info_class == "IL":
            updates["info_class"] = "DTDE"

        resolved_meta = meta.model_copy(update=updates)

        record = StoredRun(
            run_id=rid,
            created_at=datetime.now(timezone.utc).isoformat(),
            meta=resolved_meta,
            evaluation=eval_result.to_dict(),
            training_curve=training_curve.to_public_dict() if training_curve else None,
            video_relpath=video_relpath,
            checkpoint_relpath=checkpoint_relpath,
        )
        out_path = self.root / f"{rid}.json"
        out_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        return record

    def list_runs(self, task_id: str | None = None) -> list[StoredRun]:
        if not self.root.exists():
            return []
        runs: list[StoredRun] = []
        for p in sorted(self.root.glob("*.json")):
            record = StoredRun.model_validate_json(p.read_text(encoding="utf-8"))
            if task_id is None or record.evaluation.get("task_id") == task_id:
                runs.append(record)
        return runs
