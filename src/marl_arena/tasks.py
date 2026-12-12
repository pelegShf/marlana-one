"""Pluggable MARL task registry and standardized ArenaEnv interface.

Any environment family (MaMuJoCo, PettingZoo, Overcooked, custom Python envs)
can plug into MARL Arena by implementing `ArenaEnv` and calling `register_task()`.
All registered tasks automatically work with the evaluator, video recorder,
CLI, and static leaderboard website.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.metadata import version as pkg_version
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np


@dataclass
class StepResult:
    """Standardized output of a single multi-agent environment step."""

    obs: dict[str, np.ndarray]
    global_state: np.ndarray
    team_reward: float
    terminated: bool
    truncated: bool
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ArenaEnv(Protocol):
    """Minimal environment interface required by MARL Arena."""

    spec: TaskSpec

    def reset(self, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Reset with deterministic seed; return (local_obs_dict, global_state)."""
        ...

    def step(self, actions: dict[str, np.ndarray]) -> StepResult:
        """Advance one step and return standardized StepResult."""
        ...

    def render(self) -> np.ndarray | None:
        """Return an (H, W, 3) uint8 RGB frame if created with render=True, else None."""
        ...

    def close(self) -> None:
        """Release underlying simulator resources."""
        ...


@dataclass(frozen=True)
class TaskSpec:
    """Env-agnostic specification for a registered MARL Arena task."""

    task_id: str
    family: str
    description: str
    max_episode_steps: int
    agents: tuple[str, ...]
    obs_dims: dict[str, int]
    action_dims: dict[str, int]
    global_state_dim: int
    factory: Callable[[TaskSpec, bool], ArenaEnv]
    version_fn: Callable[[], str]
    action_low: float = -1.0
    action_high: float = 1.0
    action_type: str = "continuous"
    supports_render: bool = True
    public_seeds: tuple[int, ...] = tuple(range(1000, 1016))
    eval_seeds: tuple[int, ...] = tuple(range(20000, 20032))
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def max_obs_dim(self) -> int:
        return max(self.obs_dims.values())

    @property
    def max_action_dim(self) -> int:
        return max(self.action_dims.values())

    @property
    def is_homogeneous(self) -> bool:
        return (
            len(set(self.obs_dims.values())) == 1
            and len(set(self.action_dims.values())) == 1
        )

    def env_spec_version(self) -> str:
        return self.version_fn()

    def to_public_dict(self) -> dict[str, Any]:
        """JSON-serializable task descriptor consumed by the static leaderboard UI."""
        return {
            "task_id": self.task_id,
            "family": self.family,
            "description": self.description,
            "num_agents": len(self.agents),
            "agents": list(self.agents),
            "obs_dims": [self.obs_dims[a] for a in self.agents],
            "action_dims": [self.action_dims[a] for a in self.agents],
            "max_episode_steps": self.max_episode_steps,
            "global_state_dim": self.global_state_dim,
            "is_homogeneous": self.is_homogeneous,
            "supports_render": self.supports_render,
            "metadata": dict(self.metadata),
        }


TASKS: dict[str, TaskSpec] = {}


def register_task(spec: TaskSpec, *, overwrite: bool = False) -> TaskSpec:
    """Register a task so it is available to the evaluator, CLI, and leaderboard."""
    if not overwrite and spec.task_id in TASKS:
        raise ValueError(f"Task '{spec.task_id}' is already registered")
    TASKS[spec.task_id] = spec
    return spec


def get_task(task_id: str) -> TaskSpec:
    """Look up a registered task by ID."""
    if task_id not in TASKS:
        available = ", ".join(sorted(TASKS))
        raise KeyError(f"Unknown task '{task_id}'. Available tasks: {available}")
    return TASKS[task_id]


def make_env(task_id: str, *, render: bool = False) -> ArenaEnv:
    """Instantiate a registered task environment."""
    spec = get_task(task_id)
    return spec.factory(spec, render)


# ---------------------------------------------------------------------------
# Built-in MaMuJoCo adapter (gymnasium-robotics mamujoco_v1)
# ---------------------------------------------------------------------------


def get_env_spec_version() -> str:
    """Return a version fingerprint of the MaMuJoCo simulation stack."""
    gr_ver = pkg_version("gymnasium-robotics")
    mj_ver = pkg_version("mujoco")
    gym_ver = pkg_version("gymnasium")
    return f"gymnasium-robotics=={gr_ver}|mujoco=={mj_ver}|gymnasium=={gym_ver}"


class MaMuJoCoTaskEnv:
    """Deterministic ArenaEnv wrapper around gymnasium-robotics mamujoco_v1."""

    def __init__(self, spec: TaskSpec, *, render: bool = False) -> None:
        from gymnasium_robotics import mamujoco_v1

        self.spec = spec
        self._render_enabled = render
        env_kwargs: dict[str, Any] = {
            "scenario": spec.metadata["scenario"],
            "agent_conf": spec.metadata["agent_conf"],
            "agent_obsk": spec.metadata["agent_obsk"],
            "max_episode_steps": spec.max_episode_steps,
            "render_mode": "rgb_array" if render else None,
        }
        if render:
            env_kwargs["camera_name"] = "track"
            env_kwargs["width"] = 640
            env_kwargs["height"] = 360
        self._env = mamujoco_v1.parallel_env(**env_kwargs)
        if render:
            from marl_arena.render_style import apply_mujoco_theme
            apply_mujoco_theme(self._env.unwrapped.single_agent_env.unwrapped.model)
        self._step_count = 0
        self._cum_return = 0.0

    def reset(self, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        raw_obs, _ = self._env.reset(seed=seed)
        self._step_count = 0
        self._cum_return = 0.0
        obs = {
            agent: np.asarray(raw_obs[agent], dtype=np.float32)
            for agent in self.spec.agents
        }
        state = np.asarray(self._env.state(), dtype=np.float32)
        return obs, state

    def step(self, actions: dict[str, np.ndarray]) -> StepResult:
        clipped_actions = {
            agent: np.clip(
                np.asarray(actions[agent], dtype=np.float32).reshape(
                    self.spec.action_dims[agent]
                ),
                self.spec.action_low,
                self.spec.action_high,
            )
            for agent in self.spec.agents
        }
        raw_obs, rewards, terms, truncs, infos = self._env.step(clipped_actions)
        self._step_count += 1

        terminated = any(bool(terms.get(a, False)) for a in self.spec.agents)
        truncated = any(bool(truncs.get(a, False)) for a in self.spec.agents) or (
            self._step_count >= self.spec.max_episode_steps
        )
        done = terminated or truncated

        team_reward = float(
            np.mean([float(rewards[a]) for a in self.spec.agents])
        )
        self._cum_return += team_reward
        obs = {
            agent: np.asarray(raw_obs[agent], dtype=np.float32)
            for agent in self.spec.agents
        }
        state = np.asarray(self._env.state(), dtype=np.float32)

        return StepResult(
            obs=obs,
            global_state=state,
            team_reward=team_reward,
            terminated=terminated,
            truncated=truncated,
            done=done,
            info=infos,
        )

    def render(self) -> np.ndarray | None:
        if not self._render_enabled:
            return None
        from marl_arena.render_style import add_hud_overlay

        frame = self._env.render()
        if frame is None:
            return None
        arr = np.asarray(frame, dtype=np.uint8)
        return add_hud_overlay(
            arr,
            task_id=self.spec.task_id,
            step=self._step_count,
            max_steps=self.spec.max_episode_steps,
            cum_return=self._cum_return,
        )

    def close(self) -> None:
        self._env.close()


def _mamujoco_factory(spec: TaskSpec, render: bool) -> ArenaEnv:
    return MaMuJoCoTaskEnv(spec, render=render)


def register_mamujoco_task(
    *,
    task_id: str,
    scenario: str,
    agent_conf: str,
    obs_dims: dict[str, int],
    action_dims: dict[str, int],
    global_state_dim: int,
    agent_obsk: int = 1,
    max_episode_steps: int = 1000,
) -> TaskSpec:
    """Register a pinned MaMuJoCo task configuration."""
    agents = tuple(obs_dims.keys())
    return register_task(
        TaskSpec(
            task_id=task_id,
            family="mamujoco",
            description=f"MaMuJoCo {scenario} ({agent_conf}, obsk={agent_obsk})",
            max_episode_steps=max_episode_steps,
            agents=agents,
            obs_dims=obs_dims,
            action_dims=action_dims,
            global_state_dim=global_state_dim,
            factory=_mamujoco_factory,
            version_fn=get_env_spec_version,
            supports_render=True,
            metadata={
                "scenario": scenario,
                "agent_conf": agent_conf,
                "agent_obsk": agent_obsk,
            },
        ),
        overwrite=True,
    )


# Register default MaMuJoCo v1 task suite
register_mamujoco_task(
    task_id="halfcheetah-2x3",
    scenario="HalfCheetah",
    agent_conf="2x3",
    obs_dims={"agent_0": 12, "agent_1": 12},
    action_dims={"agent_0": 3, "agent_1": 3},
    global_state_dim=17,
)
register_mamujoco_task(
    task_id="halfcheetah-6x1",
    scenario="HalfCheetah",
    agent_conf="6x1",
    obs_dims={
        "agent_0": 9,
        "agent_1": 9,
        "agent_2": 8,
        "agent_3": 9,
        "agent_4": 9,
        "agent_5": 8,
    },
    action_dims={f"agent_{i}": 1 for i in range(6)},
    global_state_dim=17,
)
register_mamujoco_task(
    task_id="ant-4x2",
    scenario="Ant",
    agent_conf="4x2",
    obs_dims={f"agent_{i}": 42 for i in range(4)},
    action_dims={f"agent_{i}": 2 for i in range(4)},
    global_state_dim=105,
)
register_mamujoco_task(
    task_id="ant-2x4",
    scenario="Ant",
    agent_conf="2x4",
    obs_dims={"agent_0": 63, "agent_1": 63},
    action_dims={"agent_0": 4, "agent_1": 4},
    global_state_dim=105,
)
register_mamujoco_task(
    task_id="walker2d-2x3",
    scenario="Walker2d",
    agent_conf="2x3",
    obs_dims={"agent_0": 12, "agent_1": 12},
    action_dims={"agent_0": 3, "agent_1": 3},
    global_state_dim=17,
)
register_mamujoco_task(
    task_id="hopper-3x1",
    scenario="Hopper",
    agent_conf="3x1",
    obs_dims={"agent_0": 8, "agent_1": 9, "agent_2": 8},
    action_dims={"agent_0": 1, "agent_1": 1, "agent_2": 1},
    global_state_dim=11,
)


# ---------------------------------------------------------------------------
# Built-in PettingZoo MPE2 adapter (mpe2)
# ---------------------------------------------------------------------------


def get_mpe_spec_version() -> str:
    return f"mpe2=={pkg_version('mpe2')}"


class MPE2TaskEnv:
    """Deterministic ArenaEnv wrapper around PettingZoo MPE2 continuous tasks."""

    def __init__(self, spec: TaskSpec, *, render: bool = False) -> None:
        import os
        import mpe2

        if render:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

        self.spec = spec
        self._render_enabled = render
        mod = getattr(mpe2, spec.metadata["module"])
        self._env = mod.parallel_env(
            continuous_actions=True,
            max_cycles=spec.max_episode_steps,
            render_mode=None,
        )
        self._step_count = 0
        self._cum_return = 0.0
        self._renderer = None
        if render:
            from marl_arena.render_style import Instrument2DRenderer
            self._renderer = Instrument2DRenderer()
        self._last_obs: dict[str, np.ndarray] = {}
        self._last_state: np.ndarray = np.zeros(spec.global_state_dim, dtype=np.float32)

    def reset(self, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        raw_obs, _ = self._env.reset(seed=seed)
        self._step_count = 0
        self._cum_return = 0.0
        if self._renderer is not None:
            self._renderer.reset()
        obs = {a: np.asarray(raw_obs[a], dtype=np.float32) for a in self.spec.agents}
        state = np.asarray(self._env.state(), dtype=np.float32)
        self._last_obs = obs
        self._last_state = state
        return obs, state

    def step(self, actions: dict[str, np.ndarray]) -> StepResult:
        # Map standard MARL Arena [-1, 1] actions to MPE2 [0, 1] action range
        mapped_actions = {
            a: np.clip(
                (np.asarray(actions[a], dtype=np.float32).reshape(self.spec.action_dims[a]) + 1.0) * 0.5,
                0.0,
                1.0,
            )
            for a in self.spec.agents
        }
        raw_obs, rewards, terms, truncs, infos = self._env.step(mapped_actions)
        self._step_count += 1

        terminated = any(bool(terms.get(a, False)) for a in self.spec.agents)
        truncated = any(bool(truncs.get(a, False)) for a in self.spec.agents) or (
            self._step_count >= self.spec.max_episode_steps
        )
        done = terminated or truncated

        team_reward = float(np.mean([float(rewards.get(a, 0.0)) for a in self.spec.agents]))
        self._cum_return += team_reward
        if raw_obs:
            obs = {
                a: np.asarray(raw_obs[a], dtype=np.float32) if a in raw_obs else self._last_obs[a]
                for a in self.spec.agents
            }
            self._last_obs = obs
        else:
            obs = self._last_obs

        try:
            state = np.asarray(self._env.state(), dtype=np.float32)
            self._last_state = state
        except Exception:
            state = self._last_state

        return StepResult(
            obs=obs,
            global_state=state,
            team_reward=team_reward,
            terminated=terminated,
            truncated=truncated,
            done=done,
            info=infos,
        )

    def render(self) -> np.ndarray | None:
        if not self._render_enabled or self._renderer is None:
            return None
        return self._renderer.render_mpe(
            self._env.unwrapped.world,
            task_id=self.spec.task_id,
            step=self._step_count,
            max_steps=self.spec.max_episode_steps,
            cum_return=self._cum_return,
        )

    def close(self) -> None:
        self._env.close()


def _mpe_factory(spec: TaskSpec, render: bool) -> ArenaEnv:
    return MPE2TaskEnv(spec, render=render)


def register_mpe_task(
    *,
    task_id: str,
    module: str,
    description: str,
    obs_dims: dict[str, int],
    action_dims: dict[str, int],
    global_state_dim: int,
    max_episode_steps: int = 50,
) -> TaskSpec:
    return register_task(
        TaskSpec(
            task_id=task_id,
            family="mpe",
            description=description,
            max_episode_steps=max_episode_steps,
            agents=tuple(obs_dims.keys()),
            obs_dims=obs_dims,
            action_dims=action_dims,
            global_state_dim=global_state_dim,
            factory=_mpe_factory,
            version_fn=get_mpe_spec_version,
            supports_render=True,
            metadata={"module": module},
        ),
        overwrite=True,
    )


register_mpe_task(
    task_id="mpe-simple-spread",
    module="simple_spread_v4",
    description="MPE2 Simple Spread (3 agents, cooperative landmark coverage)",
    obs_dims={f"agent_{i}": 18 for i in range(3)},
    action_dims={f"agent_{i}": 5 for i in range(3)},
    global_state_dim=54,
    max_episode_steps=50,
)
register_mpe_task(
    task_id="mpe-simple-reference",
    module="simple_reference_v3",
    description="MPE2 Simple Reference (2 agents, cooperative communication)",
    obs_dims={"agent_0": 21, "agent_1": 21},
    action_dims={"agent_0": 15, "agent_1": 15},
    global_state_dim=42,
    max_episode_steps=50,
)


# ---------------------------------------------------------------------------
# Built-in VMAS adapter (vmas)
# ---------------------------------------------------------------------------


def get_vmas_spec_version() -> str:
    return f"vmas=={pkg_version('vmas')}"


class VMASTaskEnv:
    """Deterministic ArenaEnv wrapper around VMAS continuous multi-agent tasks."""

    def __init__(self, spec: TaskSpec, *, render: bool = False) -> None:
        import vmas

        self.spec = spec
        self._render_enabled = render
        self._vmas = vmas
        self._env = vmas.make_env(
            scenario=spec.metadata["scenario"],
            num_envs=1,
            device="cpu",
            continuous_actions=True,
            max_steps=spec.max_episode_steps,
            seed=0,
        )
        self._step_count = 0
        self._cum_return = 0.0
        self._renderer = None
        if render:
            from marl_arena.render_style import Instrument2DRenderer
            self._renderer = Instrument2DRenderer()

    def reset(self, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        self._env.seed(seed)
        raw_obs = self._env.reset()
        self._step_count = 0
        self._cum_return = 0.0
        if self._renderer is not None:
            self._renderer.reset()
        obs = {
            a: np.asarray(raw_obs[i][0].detach().cpu().numpy(), dtype=np.float32)
            for i, a in enumerate(self.spec.agents)
        }
        state = np.concatenate([obs[a] for a in self.spec.agents], axis=0).astype(np.float32)
        return obs, state

    def step(self, actions: dict[str, np.ndarray]) -> StepResult:
        import torch

        act_list = [
            torch.from_numpy(
                np.clip(
                    np.asarray(actions[a], dtype=np.float32).reshape(1, self.spec.action_dims[a]),
                    self.spec.action_low,
                    self.spec.action_high,
                )
            )
            for a in self.spec.agents
        ]
        raw_obs, rews, dones, infos = self._env.step(act_list)
        self._step_count += 1

        env_done = bool(dones[0].item())
        truncated = self._step_count >= self.spec.max_episode_steps
        terminated = env_done and not truncated
        done = env_done or truncated

        team_reward = float(np.mean([float(r[0].item()) for r in rews]))
        self._cum_return += team_reward
        obs = {
            a: np.asarray(raw_obs[i][0].detach().cpu().numpy(), dtype=np.float32)
            for i, a in enumerate(self.spec.agents)
        }
        state = np.concatenate([obs[a] for a in self.spec.agents], axis=0).astype(np.float32)

        return StepResult(
            obs=obs,
            global_state=state,
            team_reward=team_reward,
            terminated=terminated,
            truncated=truncated,
            done=done,
            info={},
        )

    def render(self) -> np.ndarray | None:
        if not self._render_enabled or self._renderer is None:
            return None
        return self._renderer.render_vmas(
            self._env.world,
            task_id=self.spec.task_id,
            step=self._step_count,
            max_steps=self.spec.max_episode_steps,
            cum_return=self._cum_return,
        )

    def close(self) -> None:
        pass


def _vmas_factory(spec: TaskSpec, render: bool) -> ArenaEnv:
    return VMASTaskEnv(spec, render=render)


def register_vmas_task(
    *,
    task_id: str,
    scenario: str,
    description: str,
    obs_dims: dict[str, int],
    action_dims: dict[str, int],
    max_episode_steps: int = 100,
) -> TaskSpec:
    return register_task(
        TaskSpec(
            task_id=task_id,
            family="vmas",
            description=description,
            max_episode_steps=max_episode_steps,
            agents=tuple(obs_dims.keys()),
            obs_dims=obs_dims,
            action_dims=action_dims,
            global_state_dim=sum(obs_dims.values()),
            factory=_vmas_factory,
            version_fn=get_vmas_spec_version,
            supports_render=True,
            metadata={"scenario": scenario},
        ),
        overwrite=True,
    )


register_vmas_task(
    task_id="vmas-balance",
    scenario="balance",
    description="VMAS Balance (3 agents, cooperative package balancing)",
    obs_dims={f"agent_{i}": 16 for i in range(3)},
    action_dims={f"agent_{i}": 2 for i in range(3)},
    max_episode_steps=100,
)
register_vmas_task(
    task_id="vmas-transport",
    scenario="transport",
    description="VMAS Transport (4 agents, cooperative heavy box pushing)",
    obs_dims={f"agent_{i}": 11 for i in range(4)},
    action_dims={f"agent_{i}": 2 for i in range(4)},
    max_episode_steps=100,
)


# ---------------------------------------------------------------------------
# Level-Based Foraging (LBF) discrete cooperative family
# ---------------------------------------------------------------------------


def get_lbf_spec_version() -> str:
    try:
        return f"lbforaging=={pkg_version('lbforaging')}"
    except Exception:
        return "lbforaging==unknown"


class LBFTaskEnv:
    """ArenaEnv wrapper for Level-Based Foraging (discrete cooperative credit assignment).

    ONNX policies output float32 action logits / Q-values of shape (1, 6);
    step() selects argmax per agent (0:None, 1:N, 2:S, 3:W, 4:E, 5:Load).
    """

    def __init__(self, spec: TaskSpec, render: bool = False) -> None:
        import gymnasium as gym
        import lbforaging  # noqa: F401

        self.spec = spec
        self._render_enabled = render
        self._gym_id: str = spec.metadata["gym_id"]
        self._env = gym.make(self._gym_id)
        self._step_count = 0
        self._cum_return = 0.0
        self._last_actions: list[int] | None = None
        if render:
            from marl_arena.render_style import Instrument2DRenderer

            self._renderer: Any = Instrument2DRenderer()
        else:
            self._renderer = None

    def _convert_obs(self, raw_obs: Any) -> tuple[dict[str, np.ndarray], np.ndarray]:
        obs_dict = {
            agent: np.asarray(raw_obs[idx], dtype=np.float32).reshape(-1)
            for idx, agent in enumerate(self.spec.agents)
        }
        state = np.concatenate([obs_dict[a] for a in self.spec.agents], axis=0).astype(np.float32)
        return obs_dict, state

    def reset(self, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        self._step_count = 0
        self._cum_return = 0.0
        self._last_actions = None
        if self._renderer is not None:
            self._renderer.reset()
        raw_obs, _ = self._env.reset(seed=int(seed))
        return self._convert_obs(raw_obs)

    def step(self, actions: dict[str, np.ndarray]) -> StepResult:
        discrete_acts: list[int] = []
        for agent in self.spec.agents:
            arr = np.asarray(actions[agent], dtype=np.float32).reshape(-1)
            if arr.size == 1:
                a_idx = int(np.clip(np.round(arr[0]), 0, self.spec.action_dims[agent] - 1))
            else:
                a_idx = int(np.argmax(arr))
            discrete_acts.append(a_idx)
        self._last_actions = discrete_acts

        raw_obs, rewards, terminated, truncated, info = self._env.step(tuple(discrete_acts))
        self._step_count += 1
        team_reward = float(sum(float(r) for r in rewards)) if isinstance(rewards, (list, tuple, np.ndarray)) else float(rewards)
        self._cum_return += team_reward
        done = bool(terminated or truncated or self._step_count >= self.spec.max_episode_steps)
        obs_dict, state = self._convert_obs(raw_obs)
        return StepResult(
            obs=obs_dict,
            global_state=state,
            team_reward=team_reward,
            terminated=bool(terminated),
            truncated=bool(truncated or (done and not terminated)),
            done=done,
            info=dict(info) if isinstance(info, dict) else {},
        )

    def render(self) -> np.ndarray | None:
        if not self._render_enabled or self._renderer is None:
            return None
        u = self._env.unwrapped
        return self._renderer.render_lbf(
            u.field,
            u.players,
            last_actions=self._last_actions,
            task_id=self.spec.task_id,
            step=self._step_count,
            max_steps=self.spec.max_episode_steps,
            cum_return=self._cum_return,
        )

    def close(self) -> None:
        self._env.close()


def _lbf_factory(spec: TaskSpec, render: bool) -> ArenaEnv:
    return LBFTaskEnv(spec, render=render)


def register_lbf_task(
    *,
    task_id: str,
    gym_id: str,
    description: str,
    num_agents: int,
    obs_dim: int,
    max_episode_steps: int = 50,
) -> TaskSpec:
    agents = tuple(f"agent_{i}" for i in range(num_agents))
    obs_dims = {a: obs_dim for a in agents}
    action_dims = {a: 6 for a in agents}
    return register_task(
        TaskSpec(
            task_id=task_id,
            family="lbf",
            description=description,
            max_episode_steps=max_episode_steps,
            agents=agents,
            obs_dims=obs_dims,
            action_dims=action_dims,
            global_state_dim=num_agents * obs_dim,
            factory=_lbf_factory,
            version_fn=get_lbf_spec_version,
            action_low=-100.0,
            action_high=100.0,
            action_type="discrete",
            supports_render=True,
            metadata={"gym_id": gym_id},
        ),
        overwrite=True,
    )


register_lbf_task(
    task_id="lbf-8x8-2p-2f-coop",
    gym_id="Foraging-8x8-2p-2f-coop-v3",
    description="Level-Based Foraging 8x8 (2 agents, 2 cooperative foods, discrete actions)",
    num_agents=2,
    obs_dim=12,
    max_episode_steps=50,
)
register_lbf_task(
    task_id="lbf-8x8-3p-3f",
    gym_id="Foraging-8x8-3p-3f-v3",
    description="Level-Based Foraging 8x8 (3 agents, 3 foods, discrete cooperative grid)",
    num_agents=3,
    obs_dim=18,
    max_episode_steps=50,
)
