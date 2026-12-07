"""Tests for one-line ONNX export helpers and `marl-arena init` starter kit."""

import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn

from marl_arena.evaluator import evaluate_policy
from marl_arena.export import export_per_agent_onnx, export_shared_onnx
from marl_arena.scaffold import scaffold_starter_project
from marl_arena.tasks import get_task


class _MLP(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, act_dim), nn.Tanh())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class _SharedMLP(nn.Module):
    def __init__(self, obs_dim: int, num_agents: int, act_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + num_agents, act_dim), nn.Tanh())

    def forward(self, obs: torch.Tensor, agent_id: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, agent_id], dim=-1))


def test_export_helpers_pass_evaluator(tmp_path: Path) -> None:
    task = get_task("halfcheetah-2x3")
    per_agent = {a: _MLP(task.obs_dims[a], task.action_dims[a]) for a in task.agents}
    export_per_agent_onnx(per_agent, "halfcheetah-2x3", tmp_path / "pa", copy_idx=0)
    res_pa = evaluate_policy(
        tmp_path / "pa", task_id="halfcheetah-2x3", use_public_seeds=True, num_episodes=1, max_episode_steps=10
    )
    assert res_pa.summary.total_episodes == 1

    shared = _SharedMLP(task.max_obs_dim, len(task.agents), task.max_action_dim)
    export_shared_onnx(shared, "halfcheetah-2x3", tmp_path / "sh", copy_idx=0)
    res_sh = evaluate_policy(
        tmp_path / "sh", task_id="halfcheetah-2x3", use_public_seeds=True, num_episodes=1, max_episode_steps=10
    )
    assert res_sh.copies[0].is_shared is True


def test_scaffold_starter_runs_and_passes_eval(tmp_path: Path) -> None:
    starter = scaffold_starter_project(tmp_path / "my_method", "ant-4x2", method_name="TestAlgo")
    assert (starter / "train.py").is_file()
    assert (starter / "meta.yaml").is_file()

    # Execute the generated train.py as a real researcher would
    proc = subprocess.run(
        [sys.executable, str(starter / "train.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    res = evaluate_policy(
        starter / "policies",
        task_id="ant-4x2",
        use_public_seeds=True,
        num_episodes=1,
        max_episode_steps=10,
    )
    assert res.summary.total_episodes == 1
