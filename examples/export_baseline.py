"""Reference PyTorch -> ONNX policy exporters for MARL Arena.

Demonstrates both supported Track 1 submission formats:
1. Per-agent stateless MLP policies (`agent_0.onnx`, `agent_1.onnx`, ...)
2. Shared recurrent GRU policy (`policy.onnx` with `obs`, `agent_id`, `hidden_in`)

Usage:
    uv run python examples/export_baseline.py --task halfcheetah-2x3 --out policies_local/mlp_baseline --mode per-agent --copies 2
    uv run python examples/export_baseline.py --task halfcheetah-2x3 --out policies_local/gru_baseline --mode shared-gru --copies 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from marl_arena.tasks import get_task


class MLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class SharedGRUPolicy(nn.Module):
    """Shared recurrent policy taking (obs, agent_id_one_hot, hidden_in)."""

    def __init__(
        self, obs_dim: int, num_agents: int, act_dim: int, hidden_dim: int = 64
    ) -> None:
        super().__init__()
        self.gru_cell = nn.GRUCell(obs_dim + num_agents, hidden_dim)
        self.head = nn.Sequential(nn.Linear(hidden_dim, act_dim), nn.Tanh())

    def forward(
        self, obs: torch.Tensor, agent_id: torch.Tensor, hidden_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, agent_id], dim=-1)
        hidden_out = self.gru_cell(x, hidden_in)
        action = self.head(hidden_out)
        return action, hidden_out


def export_per_agent_mlp(task_id: str, out_dir: Path, copies: int = 2) -> None:
    task = get_task(task_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    for copy_idx in range(copies):
        copy_dir = out_dir / f"copy_{copy_idx}"
        copy_dir.mkdir(parents=True, exist_ok=True)
        for agent_idx, agent in enumerate(task.agents):
            torch.manual_seed(copy_idx * 100 + agent_idx)
            obs_dim = task.obs_dims[agent]
            act_dim = task.action_dims[agent]
            model = MLPPolicy(obs_dim, act_dim).eval()
            dummy_obs = torch.zeros(1, obs_dim, dtype=torch.float32)

            torch.onnx.export(
                model,
                (dummy_obs,),
                str(copy_dir / f"{agent}.onnx"),
                input_names=["obs"],
                output_names=["action"],
                opset_version=17,
                dynamo=False,
            )

    meta = {
        "method_name": "Random-MLP-Baseline",
        "info_class": "IL",
        "parameter_sharing": False,
        "declared_training_steps": 0,
        "code_link": "examples/export_baseline.py",
        "track": "track1",
        "notes": f"Untrained PyTorch MLP baseline ({copies} copies)",
    }
    (out_dir / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")


def export_shared_gru(task_id: str, out_dir: Path, copies: int = 2) -> None:
    task = get_task(task_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    hidden_dim = 64
    num_agents = len(task.agents)

    for copy_idx in range(copies):
        copy_dir = out_dir / f"copy_{copy_idx}"
        copy_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(copy_idx * 1000)
        model = SharedGRUPolicy(
            obs_dim=task.max_obs_dim,
            num_agents=num_agents,
            act_dim=task.max_action_dim,
            hidden_dim=hidden_dim,
        ).eval()

        dummy_obs = torch.zeros(1, task.max_obs_dim, dtype=torch.float32)
        dummy_aid = torch.zeros(1, num_agents, dtype=torch.float32)
        dummy_h = torch.zeros(1, hidden_dim, dtype=torch.float32)

        torch.onnx.export(
            model,
            (dummy_obs, dummy_aid, dummy_h),
            str(copy_dir / "policy.onnx"),
            input_names=["obs", "agent_id", "hidden_in"],
            output_names=["action", "hidden_out"],
            opset_version=17,
            dynamo=False,
        )

    meta = {
        "method_name": "Random-SharedGRU-Baseline",
        "info_class": "CTDE",
        "parameter_sharing": True,
        "declared_training_steps": 0,
        "code_link": "examples/export_baseline.py",
        "track": "track1",
        "notes": f"Untrained shared GRU baseline ({copies} copies)",
    }
    (out_dir / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export baseline ONNX policies for MARL Arena")
    parser.add_argument("--task", default="halfcheetah-2x3")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["per-agent", "shared-gru"], default="per-agent")
    parser.add_argument("--copies", type=int, default=2)
    args = parser.parse_args()

    if args.mode == "per-agent":
        export_per_agent_mlp(args.task, args.out, copies=args.copies)
    else:
        export_shared_gru(args.task, args.out, copies=args.copies)
    print(f"Exported {args.mode} baseline to {args.out}")


if __name__ == "__main__":
    main()
