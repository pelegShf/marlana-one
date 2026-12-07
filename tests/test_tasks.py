"""Tests for the MaMuJoCo task registry and deterministic env wrapper."""

import numpy as np
import pytest

from marl_arena.tasks import TASKS, get_task, make_env


@pytest.mark.parametrize("task_id", list(TASKS.keys()))
def test_task_dimensions_match_live_env(task_id: str) -> None:
    spec = get_task(task_id)
    env = make_env(task_id)
    try:
        obs, state = env.reset(seed=123)
        assert tuple(obs.keys()) == spec.agents
        for agent in spec.agents:
            assert obs[agent].dtype == np.float32
            assert obs[agent].shape == (spec.obs_dims[agent],)
        assert state.dtype == np.float32
        assert state.shape == (spec.global_state_dim,)

        actions = {a: np.zeros(spec.action_dims[a], dtype=np.float32) for a in spec.agents}
        step = env.step(actions)
        assert np.isfinite(step.team_reward)
        assert step.global_state.shape == (spec.global_state_dim,)
    finally:
        env.close()


def test_deterministic_seeding() -> None:
    env1 = make_env("halfcheetah-2x3")
    env2 = make_env("halfcheetah-2x3")
    try:
        obs1, state1 = env1.reset(seed=42)
        obs2, state2 = env2.reset(seed=42)
        np.testing.assert_array_equal(state1, state2)
        for a in obs1:
            np.testing.assert_array_equal(obs1[a], obs2[a])

        actions = {"agent_0": np.array([0.2, -0.3, 0.5], dtype=np.float32), "agent_1": np.array([-0.1, 0.4, 0.0], dtype=np.float32)}
        r1 = env1.step(actions)
        r2 = env2.step(actions)
        assert r1.team_reward == r2.team_reward
        np.testing.assert_array_equal(r1.global_state, r2.global_state)
    finally:
        env1.close()
        env2.close()
