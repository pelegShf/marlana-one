"""Deterministic seeded rollout harness for Track 1 ONNX policies."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from marl_arena.policy import (
    DEFAULT_MAX_STEP_MS,
    MAX_POLICY_BYTES,
    PolicyValidationError,
    load_policy_copies,
)
from marl_arena.scoring import ScoreSummary, compute_score_summary
from marl_arena.tasks import get_task, make_env


@dataclass
class CopyEvalResult:
    """Raw evaluation results for one independently trained policy copy."""

    copy_name: str
    is_shared: bool
    is_recurrent: bool
    file_hashes: dict[str, str]
    bench_p95_ms: float
    max_observed_step_ms: float
    episode_returns: list[float]
    episode_lengths: list[int]


@dataclass
class EvalResult:
    """Complete evaluation output across all copies and seeds."""

    task_id: str
    env_spec_version: str
    seeds: list[int]
    max_episode_steps: int
    wall_time_seconds: float
    summary: ScoreSummary
    copies: list[CopyEvalResult]

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "env_spec_version": self.env_spec_version,
            "seeds": self.seeds,
            "max_episode_steps": self.max_episode_steps,
            "wall_time_seconds": round(self.wall_time_seconds, 3),
            "summary": self.summary.to_dict(),
            "copies": [asdict(c) for c in self.copies],
        }


def evaluate_policy(
    policy_path: Path,
    task_id: str,
    seeds: list[int] | tuple[int, ...] | None = None,
    *,
    use_public_seeds: bool = False,
    num_episodes: int | None = None,
    max_episode_steps: int | None = None,
    max_step_ms: float = DEFAULT_MAX_STEP_MS,
    max_bytes: int = MAX_POLICY_BYTES,
    expected_copies: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> EvalResult:
    """Validate and evaluate an ONNX policy submission on deterministic seeds."""
    t_start = time.perf_counter()
    task = get_task(task_id)

    if seeds is not None:
        eval_seeds = [int(s) for s in seeds]
    else:
        base_seeds = task.public_seeds if use_public_seeds else task.eval_seeds
        eval_seeds = list(base_seeds)

    if num_episodes is not None:
        if num_episodes <= 0:
            raise ValueError("num_episodes must be positive")
        if num_episodes > len(eval_seeds):
            # Extend deterministically if user requests more episodes than default seed list
            last = eval_seeds[-1]
            eval_seeds = eval_seeds + list(range(last + 1, last + 1 + (num_episodes - len(eval_seeds))))
        else:
            eval_seeds = eval_seeds[:num_episodes]

    step_limit = max_episode_steps or task.max_episode_steps
    teams = load_policy_copies(policy_path, task, max_bytes=max_bytes)

    if expected_copies is not None and len(teams) != expected_copies:
        raise PolicyValidationError(
            f"Expected {expected_copies} independently trained copies, found {len(teams)}"
        )

    copy_results: list[CopyEvalResult] = []
    env = make_env(task_id)
    total_episodes = len(teams) * len(eval_seeds)
    completed_episodes = 0

    try:
        for team in teams:
            bench_p95_ms = team.warmup_and_benchmark(max_step_ms=max_step_ms)
            ep_returns: list[float] = []
            ep_lengths: list[int] = []
            max_obs_ms = 0.0

            for seed in eval_seeds:
                obs, _ = env.reset(seed=seed)
                team.reset()
                ep_ret = 0.0
                ep_len = 0

                for _ in range(step_limit):
                    actions, step_ms = team.act(obs)
                    if step_ms > max_obs_ms:
                        max_obs_ms = step_ms
                    result = env.step(actions)
                    ep_ret += result.team_reward
                    ep_len += 1
                    obs = result.obs
                    if result.done:
                        break

                ep_returns.append(ep_ret)
                ep_lengths.append(ep_len)
                completed_episodes += 1
                if progress_callback is not None:
                    progress_callback(completed_episodes, total_episodes)

            copy_results.append(
                CopyEvalResult(
                    copy_name=team.copy_name,
                    is_shared=team.is_shared,
                    is_recurrent=team.is_recurrent,
                    file_hashes=team.file_hashes,
                    bench_p95_ms=round(bench_p95_ms, 4),
                    max_observed_step_ms=round(max_obs_ms, 4),
                    episode_returns=ep_returns,
                    episode_lengths=ep_lengths,
                )
            )
    finally:
        env.close()

    summary = compute_score_summary([c.episode_returns for c in copy_results])
    wall_time = time.perf_counter() - t_start

    return EvalResult(
        task_id=task.task_id,
        env_spec_version=task.env_spec_version(),
        seeds=eval_seeds,
        max_episode_steps=step_limit,
        wall_time_seconds=wall_time,
        summary=summary,
        copies=copy_results,
    )
