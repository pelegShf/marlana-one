"""Starter-kit scaffolder (`marl-arena init`) for researchers."""

from __future__ import annotations

from pathlib import Path

import yaml

from marl_arena.tasks import get_task


def scaffold_starter_project(
    target_dir: Path,
    task_id: str,
    *,
    method_name: str = "MyMethod",
    info_class: str = "CTDE",
) -> Path:
    """Create a ready-to-run starter directory (`train.py` + `meta.yaml`) for a task."""
    spec = get_task(task_id)
    target_dir = target_dir.expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)

    is_ctde = info_class == "CTDE"
    meta = {
        "method_name": method_name,
        "info_class": info_class,
        "parameter_sharing": False,
        "declared_training_steps": 0,
        "privileged_obs": "global_state" if is_ctde else "none",
        "privileged_reward": "centralized",
        "critic_type": "centralized_asym_ac" if is_ctde else "independent",
        "communication": "none",
        "regime": "on_policy",
        "code_link": "",
        "track": "track1",
        "notes": f"Starter submission for {spec.task_id}",
    }
    (target_dir / "meta.yaml").write_text(
        yaml.safe_dump(meta, sort_keys=False), encoding="utf-8"
    )

    train_py = f'''"""MARL Arena starter template for task '{spec.task_id}'.

Task spec:
  - Family:       {spec.family}
  - Description:  {spec.description}
  - Agents:       {list(spec.agents)}
  - Obs dims:     {spec.obs_dims}
  - Action dims:  {spec.action_dims}
  - Global state: {spec.global_state_dim}

Run:
    uv run python {target_dir.name}/train.py
    uv run marl-arena check {target_dir.name}/policies --task {spec.task_id}
    uv run marl-arena record {target_dir.name}/policies --task {spec.task_id} --meta {target_dir.name}/meta.yaml --fast
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from marl_arena.export import export_per_agent_onnx
from marl_arena.tasks import get_task, make_env


class AgentPolicy(nn.Module):
    """Replace this with your own actor network (output must be in [-1, 1])."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def main() -> None:
    task_id = "{spec.task_id}"
    task = get_task(task_id)
    env = make_env(task_id)

    # 1. Build one policy per agent (or use export_shared_onnx for parameter sharing)
    policies = {{
        agent: AgentPolicy(task.obs_dims[agent], task.action_dims[agent])
        for agent in task.agents
    }}

    # 2. Plug in your training loop here using `env.reset(seed)` and `env.step(actions)`.
    #    `global_state` is returned on every reset/step for CTDE critics.
    obs, global_state = env.reset(seed=0)
    for _ in range(10):
        with torch.no_grad():
            actions = {{
                a: policies[a](torch.from_numpy(obs[a]).unsqueeze(0)).squeeze(0).numpy()
                for a in task.agents
            }}
        step = env.step(actions)
        obs, global_state = step.obs, step.global_state
        if step.done:
            obs, global_state = env.reset(seed=1)
    env.close()

    # 3. Export trained policies to the exact MARL Arena ONNX template
    out_dir = Path(__file__).parent / "policies"
    export_per_agent_onnx(policies, task_id=task_id, out_dir=out_dir, copy_idx=0)
    print(f"Exported ONNX policies to {{out_dir}}")


if __name__ == "__main__":
    main()
'''
    (target_dir / "train.py").write_text(train_py, encoding="utf-8")
    return target_dir
