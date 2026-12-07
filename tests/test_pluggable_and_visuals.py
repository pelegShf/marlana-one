"""Tests for custom task registration, training curves, and rollout video recording."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from examples.export_baseline import export_per_agent_mlp
from marl_arena.curves import TrainingCurveLogger, load_training_curve
from marl_arena.evaluator import evaluate_policy
from marl_arena.publisher import publish_leaderboard
from marl_arena.store import LocalRunStore, SubmissionMeta
from marl_arena.tasks import StepResult, TASKS, TaskSpec, register_task
from marl_arena.video import record_rollout_video, select_representative_seed


class _DummyCustomEnv:
    """Minimal custom environment proving zero-friction pluggability."""

    def __init__(self, spec: TaskSpec, render: bool = False) -> None:
        self.spec = spec
        self._render = render
        self._t = 0

    def reset(self, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        self._t = 0
        obs = {a: np.full(self.spec.obs_dims[a], float(seed % 5), dtype=np.float32) for a in self.spec.agents}
        return obs, np.zeros(self.spec.global_state_dim, dtype=np.float32)

    def step(self, actions: dict[str, np.ndarray]) -> StepResult:
        self._t += 1
        rew = float(sum(float(np.mean(v)) for v in actions.values()))
        done = self._t >= self.spec.max_episode_steps
        obs = {a: np.zeros(self.spec.obs_dims[a], dtype=np.float32) for a in self.spec.agents}
        return StepResult(
            obs=obs,
            global_state=np.zeros(self.spec.global_state_dim, dtype=np.float32),
            team_reward=rew,
            terminated=False,
            truncated=done,
            done=done,
        )

    def render(self) -> np.ndarray | None:
        if not self._render:
            return None
        return np.full((64, 64, 3), min(255, self._t * 10), dtype=np.uint8)

    def close(self) -> None:
        pass


class _SimpleActor(nn.Module):
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(obs[:, :2])


def test_custom_env_registration_eval_curve_and_video(tmp_path: Path) -> None:
    task_id = "custom-toy-2a"
    register_task(
        TaskSpec(
            task_id=task_id,
            family="custom",
            description="Toy 2-agent custom environment",
            max_episode_steps=10,
            agents=("agent_0", "agent_1"),
            obs_dims={"agent_0": 4, "agent_1": 4},
            action_dims={"agent_0": 2, "agent_1": 2},
            global_state_dim=8,
            factory=lambda spec, render: _DummyCustomEnv(spec, render=render),
            version_fn=lambda: "custom-toy==0.1",
            supports_render=True,
        ),
        overwrite=True,
    )
    try:
        policy_path = tmp_path / "policy.onnx"
        torch.onnx.export(
            _SimpleActor().eval(),
            (torch.zeros(1, 4, dtype=torch.float32),),
            str(policy_path),
            input_names=["obs"],
            output_names=["action"],
            opset_version=17,
            dynamo=False,
        )

        res = evaluate_policy(policy_path, task_id=task_id, use_public_seeds=True, num_episodes=3)
        assert res.env_spec_version == "custom-toy==0.1"
        assert res.summary.total_episodes == 3

        # Training curve roundtrip (JSON)
        logger = TrainingCurveLogger()
        logger.log(0, 1.0, 0.2)
        logger.log(100, 5.0, 0.5)
        curve_path = logger.save(tmp_path / "training_curve.json")
        loaded_curve = load_training_curve(curve_path)
        assert loaded_curve.max_step == 100
        assert loaded_curve.auc == 3.0

        # Video rendering from custom env
        copy_idx, rep_seed = select_representative_seed(res)
        mp4 = record_rollout_video(
            policy_path,
            task_id=task_id,
            seed=rep_seed,
            output_path=tmp_path / "videos" / "test.mp4",
            copy_index=copy_idx,
            max_steps=10,
        )
        assert mp4 is not None and mp4.is_file() and mp4.stat().st_size > 0

        # Store + publish includes family, curve, AUC, and video_url
        store = LocalRunStore(tmp_path / "runs")
        store.save(
            SubmissionMeta(method_name="ToyAgent", declared_training_steps=100),
            res,
            training_curve=loaded_curve,
            video_relpath="videos/test.mp4",
        )
        payload = publish_leaderboard(store_dir=tmp_path / "runs", output_path=tmp_path / "lb.json")
        assert payload["tasks"][task_id]["family"] == "custom"
        entry = payload["leaderboard"][task_id][0]
        assert entry["video_url"] == "videos/test.mp4"
        assert entry["curve_auc"] == 3.0
        assert len(entry["training_curve"]["points"]) == 2
    finally:
        TASKS.pop(task_id, None)


def test_mamujoco_video_render(tmp_path: Path) -> None:
    policy_dir = tmp_path / "mlp"
    export_per_agent_mlp("halfcheetah-2x3", policy_dir, copies=1)
    mp4 = record_rollout_video(
        policy_dir,
        task_id="halfcheetah-2x3",
        seed=1000,
        output_path=tmp_path / "cheetah.mp4",
        max_steps=15,
    )
    assert mp4 is not None and mp4.is_file() and mp4.stat().st_size > 0
