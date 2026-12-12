"""Static leaderboard JSON publisher (aggregates, curves, and video links)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from marl_arena.store import LocalRunStore
from marl_arena.tasks import TASKS


def build_leaderboard_payload(store: LocalRunStore) -> dict[str, Any]:
    """Assemble the static leaderboard JSON payload from stored runs."""
    runs = store.list_runs()
    entries_by_task: dict[str, list[dict[str, Any]]] = {tid: [] for tid in TASKS}

    for run in runs:
        ev = run.evaluation
        task_id = ev["task_id"]
        summary = ev["summary"]
        copies = ev.get("copies", [])
        max_p95_ms = max((c.get("bench_p95_ms", 0.0) for c in copies), default=0.0)
        is_recurrent = any(c.get("is_recurrent", False) for c in copies)
        curve = run.training_curve

        entry = {
            "run_id": run.run_id,
            "created_at": run.created_at,
            "task_id": task_id,
            "method_name": run.meta.method_name,
            "info_class": "DTDE" if (run.meta.info_class or "DTDE") == "IL" else (run.meta.info_class or "DTDE"),
            "model_based": bool(getattr(run.meta, "model_based", False)),
            "parameter_sharing": bool(
                any(c.get("is_shared", False) for c in copies)
                if copies
                else (run.meta.parameter_sharing or False)
            ),
            "declared_training_steps": int(
                run.meta.declared_training_steps
                if run.meta.declared_training_steps is not None
                else (curve.get("max_step", 0) if isinstance(curve, dict) else 0)
            ),
            "privileged_obs": run.meta.privileged_obs,
            "privileged_reward": run.meta.privileged_reward,
            "critic_type": run.meta.critic_type,
            "communication": run.meta.communication,
            "regime": run.meta.regime,
            "tuning_mode": run.meta.tuning_mode,
            "hyperparams": run.meta.hyperparams,
            "track": run.meta.track,
            "code_link": run.meta.code_link,
            "notes": run.meta.notes,
            "is_recurrent": is_recurrent,
            "env_spec_version": ev.get("env_spec_version", ""),
            "bench_p95_ms": round(max_p95_ms, 3),
            # Public aggregates only (no per-episode returns)
            "iqm": round(float(summary["iqm"]), 3),
            "iqm_ci_low": round(float(summary["iqm_ci_low"]), 3),
            "iqm_ci_high": round(float(summary["iqm_ci_high"]), 3),
            "mean": round(float(summary["mean"]), 3),
            "median": round(float(summary["median"]), 3),
            "std": round(float(summary["std"]), 3),
            "num_copies": int(summary["num_copies"]),
            "episodes_per_copy": int(summary["episodes_per_copy"]),
            "total_episodes": int(summary["total_episodes"]),
            # Optional visuals, checkpoint bundle & sample efficiency
            "video_url": run.video_relpath,
            "checkpoint_url": run.checkpoint_relpath,
            "curve_auc": curve.get("auc") if isinstance(curve, dict) else None,
            "training_curve": curve,
        }
        entries_by_task.setdefault(task_id, []).append(entry)

    for task_id, entries in entries_by_task.items():
        entries.sort(key=lambda e: e["iqm"], reverse=True)
        for rank, entry in enumerate(entries, start=1):
            entry["rank"] = rank

    tasks_meta = {tid: spec.to_public_dict() for tid, spec in TASKS.items()}
    # Ensure any custom task present in stored runs still renders cleanly on the web UI
    for tid in entries_by_task:
        if tid not in tasks_meta:
            tasks_meta[tid] = {
                "task_id": tid,
                "family": "custom",
                "description": tid,
                "num_agents": None,
                "supports_render": False,
            }

    return {
        "schema_version": "1.2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tasks": tasks_meta,
        "leaderboard": entries_by_task,
    }


def publish_leaderboard(
    store_dir: Path = Path("data/runs"),
    output_path: Path = Path("web/leaderboard.json"),
) -> dict[str, Any]:
    """Publish stored runs to a static leaderboard JSON file."""
    store = LocalRunStore(store_dir)
    payload = build_leaderboard_payload(store)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
