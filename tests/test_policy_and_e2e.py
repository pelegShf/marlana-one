"""End-to-end tests for ONNX validation, evaluation, storage, and publishing."""

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from examples.export_baseline import export_per_agent_mlp, export_shared_gru
from marl_arena.evaluator import evaluate_policy
from marl_arena.policy import PolicyValidationError, load_policy_copies
from marl_arena.publisher import publish_leaderboard
from marl_arena.store import LocalRunStore, load_meta
from marl_arena.tasks import get_task


class _NaNPolicy(nn.Module):
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.full((1, 3), float("nan"), dtype=torch.float32) + obs[:, :3] * 0.0


def test_per_agent_mlp_end_to_end(tmp_path: Path) -> None:
    policy_dir = tmp_path / "mlp"
    export_per_agent_mlp("halfcheetah-2x3", policy_dir, copies=2)

    res = evaluate_policy(
        policy_dir,
        task_id="halfcheetah-2x3",
        use_public_seeds=True,
        num_episodes=2,
        max_episode_steps=20,
    )
    assert res.summary.num_copies == 2
    assert res.summary.episodes_per_copy == 2
    assert res.summary.total_episodes == 4
    assert all(not c.is_shared and not c.is_recurrent for c in res.copies)

    # Save to local store and publish static leaderboard.json
    meta = load_meta(policy_dir / "meta.yaml")
    store = LocalRunStore(tmp_path / "runs")
    record = store.save(meta, res)
    assert record.meta.method_name == "Random-MLP-Baseline"

    lb_path = tmp_path / "leaderboard.json"
    payload = publish_leaderboard(store_dir=tmp_path / "runs", output_path=lb_path)
    entries = payload["leaderboard"]["halfcheetah-2x3"]
    assert len(entries) == 1
    assert entries[0]["rank"] == 1
    assert entries[0]["method_name"] == "Random-MLP-Baseline"
    # Verify per-episode returns are NOT leaked to public leaderboard JSON
    assert "episode_returns" not in entries[0]


def test_shared_gru_on_heterogeneous_task(tmp_path: Path) -> None:
    # halfcheetah-6x1 has heterogeneous obs dims [9, 9, 8, 9, 9, 8]
    policy_dir = tmp_path / "gru_6x1"
    export_shared_gru("halfcheetah-6x1", policy_dir, copies=1)

    res = evaluate_policy(
        policy_dir,
        task_id="halfcheetah-6x1",
        use_public_seeds=True,
        num_episodes=2,
        max_episode_steps=15,
    )
    assert res.summary.num_copies == 1
    assert res.copies[0].is_shared is True
    assert res.copies[0].is_recurrent is True


def test_rejects_wrong_obs_shape(tmp_path: Path) -> None:
    policy_dir = tmp_path / "wrong_task_policy"
    # Export for halfcheetah-2x3 (obs=12) and validate against ant-4x2 (obs=42)
    export_per_agent_mlp("halfcheetah-2x3", policy_dir, copies=1)
    with pytest.raises(PolicyValidationError):
        load_policy_copies(policy_dir, get_task("ant-4x2"))


def test_rejects_nan_actions(tmp_path: Path) -> None:
    nan_path = tmp_path / "policy.onnx"
    model = _NaNPolicy().eval()
    torch.onnx.export(
        model,
        (torch.zeros(1, 12, dtype=torch.float32),),
        str(nan_path),
        input_names=["obs"],
        output_names=["action"],
        opset_version=17,
        dynamo=False,
    )
    with pytest.raises(PolicyValidationError, match="Non-finite action"):
        evaluate_policy(
            nan_path,
            task_id="halfcheetah-2x3",
            use_public_seeds=True,
            num_episodes=1,
            max_episode_steps=5,
        )
