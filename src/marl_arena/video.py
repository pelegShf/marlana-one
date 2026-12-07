"""Offscreen policy rollout video recorder (works with any renderable ArenaEnv)."""

from __future__ import annotations

from pathlib import Path

import imageio.v3 as iio
import numpy as np

from marl_arena.evaluator import EvalResult
from marl_arena.policy import load_policy_copies
from marl_arena.tasks import get_task, make_env


def select_representative_seed(eval_result: EvalResult) -> tuple[int, int]:
    """Pick (copy_index, seed) for the median-return episode of copy 0."""
    copy0 = eval_result.copies[0]
    returns = np.asarray(copy0.episode_returns, dtype=np.float64)
    median_val = float(np.median(returns))
    ep_idx = int(np.argmin(np.abs(returns - median_val)))
    return 0, int(eval_result.seeds[ep_idx])


def record_rollout_video(
    policy_path: Path,
    task_id: str,
    seed: int,
    output_path: Path,
    *,
    copy_index: int = 0,
    max_steps: int = 300,
    fps: int = 30,
) -> Path | None:
    """Replay one seeded episode with render=True and encode an H.264 MP4 video."""
    task = get_task(task_id)
    if not task.supports_render:
        return None

    teams = load_policy_copies(policy_path, task)
    team = teams[min(copy_index, len(teams) - 1)]

    env = make_env(task_id, render=True)
    frames: list[np.ndarray] = []
    try:
        obs, _ = env.reset(seed=seed)
        team.reset()
        first = env.render()
        if first is not None:
            frames.append(first)

        for _ in range(max_steps):
            actions, _ = team.act(obs)
            step = env.step(actions)
            frame = env.render()
            if frame is not None:
                frames.append(frame)
            obs = step.obs
            if step.done:
                break
    finally:
        env.close()

    if not frames:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Write browser-compatible H.264 (yuv420p) MP4
    iio.imwrite(
        output_path,
        frames,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=16,
    )
    return output_path
