"""Tuned vectorized IPPO & MAPPO trainer for MARL Arena (HARL / MAPPO recipe).

Implements the standard MaMuJoCo PPO recipe (Yu et al., NeurIPS 2022; PKU-MARL HARL):
  - Vectorized parallel environments (SubprocVecEnv) with timeout bootstrapping
  - Orthogonal initialization + LayerNorm + Tanh MLP (hidden_dim=128)
  - Running observation normalization baked directly into exported ONNX actors
  - ValueNorm (running return normalization) + Huber critic loss
  - Multi-seed training -> copy_0/, copy_1/, ... + averaged training_curve.json + meta.yaml

Usage:
    uv run python examples/train_ppo.py --algo mappo --task halfcheetah-2x3 --total-steps 500000 --seeds 0,1,2 --out policies_local/mappo_500k
    uv run python examples/train_ppo.py --algo ippo  --task halfcheetah-2x3 --total-steps 500000 --seeds 0,1,2 --out policies_local/ippo_500k
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml

from marl_arena.curves import TrainingCurveLogger
from marl_arena.export import export_per_agent_onnx, export_shared_onnx
from marl_arena.tasks import get_task, make_env


# ---------------------------------------------------------------------------
# Normalization utilities
# ---------------------------------------------------------------------------


class RunningMeanStd:
    """Online Welford mean/variance tracker for observation normalization."""

    def __init__(self, shape: int, eps: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0).astype(np.float32)


class ValueNorm:
    """Exponential-moving-average value target normalizer (MAPPO / HARL ValueNorm)."""

    def __init__(self, beta: float = 0.99999, eps: float = 1e-5) -> None:
        self.beta = beta
        self.eps = eps
        self.running_mean = 0.0
        self.running_mean_sq = 0.0
        self.debiasing_term = 0.0

    def update(self, x: np.ndarray) -> None:
        batch_mean = float(np.mean(x))
        batch_sq = float(np.mean(np.square(x)))
        w = 1.0 - self.beta
        self.running_mean = self.beta * self.running_mean + w * batch_mean
        self.running_mean_sq = self.beta * self.running_mean_sq + w * batch_sq
        self.debiasing_term = self.beta * self.debiasing_term + w

    @property
    def mean_std(self) -> tuple[float, float]:
        if self.debiasing_term < self.eps:
            return 0.0, 1.0
        mean = self.running_mean / self.debiasing_term
        mean_sq = self.running_mean_sq / self.debiasing_term
        var = max(mean_sq - mean * mean, 1e-2)
        return mean, float(np.sqrt(var))

    def normalize(self, x: np.ndarray) -> np.ndarray:
        mean, std = self.mean_std
        return ((x - mean) / std).astype(np.float32)

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        mean, std = self.mean_std
        return (x * std + mean).astype(np.float32)


# ---------------------------------------------------------------------------
# Vectorized environment runner (SubprocVecEnv)
# ---------------------------------------------------------------------------


def _worker_loop(conn: Any, task_id: str, base_seed: int) -> None:
    env = make_env(task_id)
    agents = list(env.spec.agents)
    ep_seed = base_seed
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                seed = int(data)
                ep_seed = seed
                obs, gs = env.reset(seed=seed)
                conn.send((obs, gs))
            elif cmd == "step":
                step = env.step(data)
                final_obs = step.obs
                final_gs = step.global_state
                if step.done:
                    ep_seed += 1000
                    next_obs, next_gs = env.reset(seed=ep_seed)
                else:
                    next_obs, next_gs = step.obs, step.global_state
                conn.send((
                    next_obs,
                    next_gs,
                    float(step.team_reward),
                    bool(step.terminated),
                    bool(step.truncated),
                    bool(step.done),
                    final_obs,
                    final_gs,
                ))
            elif cmd == "close":
                break
    finally:
        env.close()
        conn.close()


class VecArenaEnv:
    """Multiprocessing vectorized wrapper around MARL Arena's `make_env`."""

    def __init__(self, task_id: str, num_envs: int, base_seed: int) -> None:
        self.task_id = task_id
        self.num_envs = num_envs
        self.spec = get_task(task_id)
        self.agents = list(self.spec.agents)
        self._sync = num_envs <= 1

        if self._sync:
            self._env = make_env(task_id)
            self._ep_seed = base_seed
        else:
            ctx = mp.get_context("spawn")
            self._conns = []
            self._procs = []
            for i in range(num_envs):
                parent_conn, child_conn = ctx.Pipe()
                p = ctx.Process(
                    target=_worker_loop,
                    args=(child_conn, task_id, base_seed + i),
                    daemon=True,
                )
                p.start()
                child_conn.close()
                self._conns.append(parent_conn)
                self._procs.append(p)

    def reset(self, base_seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        if self._sync:
            self._ep_seed = base_seed
            obs, gs = self._env.reset(seed=base_seed)
            return ({a: obs[a][None, :] for a in self.agents}, gs[None, :])

        for i, conn in enumerate(self._conns):
            conn.send(("reset", base_seed + i))
        results = [conn.recv() for conn in self._conns]
        obs_batch = {a: np.stack([r[0][a] for r in results], axis=0) for a in self.agents}
        gs_batch = np.stack([r[1] for r in results], axis=0)
        return obs_batch, gs_batch

    def step(
        self, actions_batch: dict[str, np.ndarray]
    ) -> tuple[
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, np.ndarray],
        np.ndarray,
    ]:
        if self._sync:
            act_dict = {a: actions_batch[a][0] for a in self.agents}
            s = self._env.step(act_dict)
            final_obs, final_gs = s.obs, s.global_state
            if s.done:
                self._ep_seed += 1000
                next_obs, next_gs = self._env.reset(seed=self._ep_seed)
            else:
                next_obs, next_gs = s.obs, s.global_state
            return (
                {a: next_obs[a][None, :] for a in self.agents},
                next_gs[None, :],
                np.array([s.team_reward], dtype=np.float32),
                np.array([s.terminated], dtype=bool),
                np.array([s.truncated], dtype=bool),
                np.array([s.done], dtype=bool),
                {a: final_obs[a][None, :] for a in self.agents},
                final_gs[None, :],
            )

        for i, conn in enumerate(self._conns):
            act_dict = {a: actions_batch[a][i] for a in self.agents}
            conn.send(("step", act_dict))
        res = [conn.recv() for conn in self._conns]
        next_obs = {a: np.stack([r[0][a] for r in res], axis=0) for a in self.agents}
        next_gs = np.stack([r[1] for r in res], axis=0)
        rewards = np.array([r[2] for r in res], dtype=np.float32)
        terminated = np.array([r[3] for r in res], dtype=bool)
        truncated = np.array([r[4] for r in res], dtype=bool)
        dones = np.array([r[5] for r in res], dtype=bool)
        final_obs = {a: np.stack([r[6][a] for r in res], axis=0) for a in self.agents}
        final_gs = np.stack([r[7] for r in res], axis=0)
        return next_obs, next_gs, rewards, terminated, truncated, dones, final_obs, final_gs

    def close(self) -> None:
        if self._sync:
            self._env.close()
        else:
            for conn in self._conns:
                try:
                    conn.send(("close", None))
                except Exception:
                    pass
            for p in self._procs:
                p.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Networks (HARL / MAPPO orthogonal init + LayerNorm)
# ---------------------------------------------------------------------------


def _ortho_linear(in_dim: int, out_dim: int, gain: float) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(obs_dim),
            _ortho_linear(obs_dim, hidden_dim, gain=np.sqrt(2)),
            nn.Tanh(),
            nn.LayerNorm(hidden_dim),
            _ortho_linear(hidden_dim, hidden_dim, gain=np.sqrt(2)),
            nn.Tanh(),
            nn.LayerNorm(hidden_dim),
            _ortho_linear(hidden_dim, act_dim, gain=0.01),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu = self.mean(obs)
        std = torch.exp(self.log_std.clamp(-3.0, 0.5))
        dist = torch.distributions.Normal(mu, std)
        raw_action = dist.sample()
        log_prob = dist.log_prob(raw_action).sum(dim=-1)
        return raw_action, log_prob

    def evaluate(self, obs: torch.Tensor, raw_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu = self.mean(obs)
        std = torch.exp(self.log_std.clamp(-3.0, 0.5))
        dist = torch.distributions.Normal(mu, std)
        log_prob = dist.log_prob(raw_action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy


class CriticNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            _ortho_linear(in_dim, hidden_dim, gain=np.sqrt(2)),
            nn.Tanh(),
            nn.LayerNorm(hidden_dim),
            _ortho_linear(hidden_dim, hidden_dim, gain=np.sqrt(2)),
            nn.Tanh(),
            nn.LayerNorm(hidden_dim),
            _ortho_linear(hidden_dim, 1, gain=1.0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ExportableNormalizedActor(nn.Module):
    """Wraps a trained ActorNet with frozen obs normalization for standalone ONNX export."""

    def __init__(self, actor: ActorNet, mean: np.ndarray, var: np.ndarray) -> None:
        super().__init__()
        self.actor = actor
        self.register_buffer("obs_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("obs_std", torch.tensor(np.sqrt(var + 1e-8), dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        norm_obs = torch.clamp((obs - self.obs_mean) / self.obs_std, -10.0, 10.0)
        return torch.tanh(self.actor.net(norm_obs))


class ExportableSharedActor(nn.Module):
    """Wraps a parameter-shared ActorNet with frozen obs normalization + agent_id concat."""

    def __init__(self, actor: ActorNet, mean: np.ndarray, var: np.ndarray) -> None:
        super().__init__()
        self.actor = actor
        self.register_buffer("obs_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("obs_std", torch.tensor(np.sqrt(var + 1e-8), dtype=torch.float32))

    def forward(self, obs: torch.Tensor, agent_id: torch.Tensor) -> torch.Tensor:
        norm_obs = torch.clamp((obs - self.obs_mean) / self.obs_std, -10.0, 10.0)
        return torch.tanh(self.actor.net(torch.cat([norm_obs, agent_id], dim=-1)))


def _pad_obs(arr: np.ndarray, max_dim: int) -> np.ndarray:
    if arr.shape[-1] == max_dim:
        return arr
    pad_w = [(0, 0)] * (arr.ndim - 1) + [(0, max_dim - arr.shape[-1])]
    return np.pad(arr, pad_w, mode="constant", constant_values=0.0)


# ---------------------------------------------------------------------------
# Deterministic evaluation on public seeds
# ---------------------------------------------------------------------------


def eval_deterministic(
    task_id: str,
    actors: dict[str, ActorNet] | None,
    obs_norms: dict[str, RunningMeanStd] | None,
    seeds: tuple[int, ...],
    max_steps: int,
    *,
    shared_actor: ActorNet | None = None,
    shared_obs_norm: RunningMeanStd | None = None,
) -> tuple[float, float]:
    env = make_env(task_id)
    spec = env.spec
    agents = list(spec.agents)
    n_agents = len(agents)
    returns: list[float] = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            ep_ret = 0.0
            for _ in range(max_steps):
                actions = {}
                with torch.no_grad():
                    if shared_actor is not None and shared_obs_norm is not None:
                        for idx, a in enumerate(agents):
                            padded = _pad_obs(obs[a], spec.max_obs_dim)
                            norm_o = shared_obs_norm.normalize(padded)
                            aid = np.zeros(n_agents, dtype=np.float32)
                            aid[idx] = 1.0
                            inp = torch.from_numpy(np.concatenate([norm_o, aid], axis=-1)).unsqueeze(0)
                            act_full = shared_actor.mean(inp).squeeze(0).numpy().astype(np.float32)
                            actions[a] = act_full[: spec.action_dims[a]]
                    else:
                        assert actors is not None and obs_norms is not None
                        for a, actor in actors.items():
                            o = torch.from_numpy(obs_norms[a].normalize(obs[a])).unsqueeze(0)
                            actions[a] = actor.mean(o).squeeze(0).numpy().astype(np.float32)
                step = env.step(actions)
                ep_ret += step.team_reward
                obs = step.obs
                if step.done:
                    break
            returns.append(ep_ret)
    finally:
        env.close()
    return float(np.mean(returns)), float(np.std(returns))


# ---------------------------------------------------------------------------
# Single-seed training loop
# ---------------------------------------------------------------------------


def train_single_seed(
    *,
    algo: str,
    task_id: str,
    seed: int,
    total_steps: int,
    num_envs: int,
    rollout_len: int,
    hidden_dim: int,
    lr: float,
    gamma: float,
    gae_lambda: float,
    clip_eps: float,
    ppo_epochs: int,
    num_minibatches: int,
    entropy_coef: float,
    eval_every: int,
    eval_episodes: int,
    eval_max_steps: int,
    share_params: bool = False,
) -> tuple[Any, list[tuple[int, float, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    spec = get_task(task_id)
    agents = list(spec.agents)
    n_agents = len(agents)
    is_centralized = algo in ("mappo", "happo")
    is_happo = algo == "happo"

    if share_params and is_happo:
        raise ValueError("HAPPO requires per-agent actors (cannot use --share-params)")

    max_act_dim = max(spec.action_dims.values())
    if share_params:
        if len(set(spec.action_dims.values())) != 1:
            raise ValueError(f"--share-params requires uniform action_dims, got {spec.action_dims}")
        shared_actor: ActorNet | None = ActorNet(
            spec.max_obs_dim + n_agents, max_act_dim, hidden_dim=hidden_dim
        )
        shared_actor_opt: torch.optim.Adam | None = torch.optim.Adam(
            shared_actor.parameters(), lr=lr, eps=1e-5
        )
        shared_obs_norm: RunningMeanStd | None = RunningMeanStd(spec.max_obs_dim)
        actors = None
        actor_opts = {}
        obs_norms = None
    else:
        shared_actor = None
        shared_actor_opt = None
        shared_obs_norm = None
        actors = {a: ActorNet(spec.obs_dims[a], spec.action_dims[a], hidden_dim=hidden_dim) for a in agents}
        actor_opts = {a: torch.optim.Adam(actors[a].parameters(), lr=lr, eps=1e-5) for a in agents}
        obs_norms = {a: RunningMeanStd(spec.obs_dims[a]) for a in agents}

    if is_centralized:
        shared_critic = CriticNet(spec.global_state_dim, hidden_dim=hidden_dim)
        critic_opt = torch.optim.Adam(shared_critic.parameters(), lr=lr, eps=1e-5)
        gs_norm = RunningMeanStd(spec.global_state_dim)
        val_norm = ValueNorm()
    else:
        critics = {a: CriticNet(spec.obs_dims[a], hidden_dim=hidden_dim) for a in agents}
        critic_opts = {a: torch.optim.Adam(critics[a].parameters(), lr=lr, eps=1e-5) for a in agents}
        val_norms = {a: ValueNorm() for a in agents}

    vec_env = VecArenaEnv(task_id, num_envs=num_envs, base_seed=seed * 1000)
    obs, gs = vec_env.reset(base_seed=seed * 1000)

    eval_seeds = spec.public_seeds[:eval_episodes]
    curve_pts: list[tuple[int, float, float]] = []

    m0, s0 = eval_deterministic(
        task_id,
        actors,
        obs_norms,
        eval_seeds,
        max_steps=eval_max_steps,
        shared_actor=shared_actor,
        shared_obs_norm=shared_obs_norm,
    )
    curve_pts.append((0, m0, s0))
    print(f"  [seed={seed}] step=0/{total_steps}  eval_return={m0:.1f} ± {s0:.1f}", flush=True)

    batch_steps = num_envs * rollout_len
    num_updates = max(1, total_steps // batch_steps)
    env_steps = 0
    next_eval_step = eval_every
    t0 = time.perf_counter()

    # Precomputed one-hot agent IDs [num_envs, n_agents]
    agent_id_batches = {}
    for idx, a in enumerate(agents):
        aid = np.zeros((num_envs, n_agents), dtype=np.float32)
        aid[:, idx] = 1.0
        agent_id_batches[a] = aid

    try:
        for update in range(1, num_updates + 1):
            # Linear LR decay
            frac = max(0.05, 1.0 - (update - 1) / max(1, num_updates))
            cur_lr = lr * frac
            if share_params and shared_actor_opt is not None:
                for pg in shared_actor_opt.param_groups:
                    pg["lr"] = cur_lr
            else:
                for opt in actor_opts.values():
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
            if is_centralized:
                for pg in critic_opt.param_groups:
                    pg["lr"] = cur_lr
            else:
                for opt in critic_opts.values():
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr

            # Rollout buffers: shape [T, N, ...]
            obs_buf_dim = {a: (spec.max_obs_dim + n_agents if share_params else spec.obs_dims[a]) for a in agents}
            buf_obs = {a: np.zeros((rollout_len, num_envs, obs_buf_dim[a]), dtype=np.float32) for a in agents}
            buf_act = {a: np.zeros((rollout_len, num_envs, spec.action_dims[a]), dtype=np.float32) for a in agents}
            buf_lp = {a: np.zeros((rollout_len, num_envs), dtype=np.float32) for a in agents}
            buf_val = {a: np.zeros((rollout_len, num_envs), dtype=np.float32) for a in agents}
            buf_gs = np.zeros((rollout_len, num_envs, spec.global_state_dim), dtype=np.float32)
            buf_rew = np.zeros((rollout_len, num_envs), dtype=np.float32)
            buf_term = np.zeros((rollout_len, num_envs), dtype=np.float32)
            buf_done = np.zeros((rollout_len, num_envs), dtype=np.float32)
            buf_trunc_boot = {a: np.zeros((rollout_len, num_envs), dtype=np.float32) for a in agents}

            for t in range(rollout_len):
                if share_params and shared_obs_norm is not None:
                    for a in agents:
                        padded = _pad_obs(obs[a], spec.max_obs_dim)
                        shared_obs_norm.update(padded)
                    for a in agents:
                        padded = _pad_obs(obs[a], spec.max_obs_dim)
                        norm_o = shared_obs_norm.normalize(padded)
                        buf_obs[a][t] = np.concatenate([norm_o, agent_id_batches[a]], axis=-1)
                else:
                    assert obs_norms is not None
                    for a in agents:
                        obs_norms[a].update(obs[a])
                        buf_obs[a][t] = obs_norms[a].normalize(obs[a])

                if is_centralized:
                    gs_norm.update(gs)
                    buf_gs[t] = gs_norm.normalize(gs)

                env_actions: dict[str, np.ndarray] = {}
                with torch.no_grad():
                    if is_centralized:
                        v_norm = shared_critic(torch.from_numpy(buf_gs[t])).numpy()
                        v_denorm = val_norm.denormalize(v_norm)
                    for a in agents:
                        o_t = torch.from_numpy(buf_obs[a][t])
                        if share_params and shared_actor is not None:
                            raw_a, lp = shared_actor.act(o_t)
                        else:
                            assert actors is not None
                            raw_a, lp = actors[a].act(o_t)
                        raw_np = raw_a.numpy()
                        buf_act[a][t] = raw_np
                        buf_lp[a][t] = lp.numpy()
                        env_actions[a] = np.clip(raw_np, spec.action_low, spec.action_high).astype(np.float32)
                        if is_centralized:
                            buf_val[a][t] = v_denorm
                        else:
                            o_crit = o_t[:, : spec.obs_dims[a]] if share_params else o_t
                            vn = critics[a](o_crit).numpy()
                            buf_val[a][t] = val_norms[a].denormalize(vn)

                next_obs, next_gs, rew, terminated, truncated, dones, final_obs, final_gs = vec_env.step(env_actions)
                buf_rew[t] = rew
                buf_term[t] = terminated.astype(np.float32)
                buf_done[t] = dones.astype(np.float32)

                # Bootstrap value on timeout truncations
                trunc_mask = truncated & (~terminated)
                if np.any(trunc_mask):
                    with torch.no_grad():
                        if is_centralized:
                            fgs_n = gs_norm.normalize(final_gs[trunc_mask])
                            bv = val_norm.denormalize(shared_critic(torch.from_numpy(fgs_n)).numpy())
                            for a in agents:
                                buf_trunc_boot[a][t, trunc_mask] = bv
                        else:
                            for a in agents:
                                if share_params and shared_obs_norm is not None:
                                    fo_n = shared_obs_norm.normalize(_pad_obs(final_obs[a][trunc_mask], spec.max_obs_dim))[
                                        :, : spec.obs_dims[a]
                                    ]
                                else:
                                    assert obs_norms is not None
                                    fo_n = obs_norms[a].normalize(final_obs[a][trunc_mask])
                                bv = val_norms[a].denormalize(critics[a](torch.from_numpy(fo_n)).numpy())
                                buf_trunc_boot[a][t, trunc_mask] = bv

                obs, gs = next_obs, next_gs
                env_steps += num_envs

            # Final bootstrap values at t = rollout_len
            with torch.no_grad():
                if is_centralized:
                    last_gs_n = gs_norm.normalize(gs)
                    last_v_shared = val_norm.denormalize(shared_critic(torch.from_numpy(last_gs_n)).numpy())
                    last_vals = {a: last_v_shared for a in agents}
                else:
                    last_vals = {}
                    for a in agents:
                        if share_params and shared_obs_norm is not None:
                            lo_n = shared_obs_norm.normalize(_pad_obs(obs[a], spec.max_obs_dim))[:, : spec.obs_dims[a]]
                        else:
                            assert obs_norms is not None
                            lo_n = obs_norms[a].normalize(obs[a])
                        last_vals[a] = val_norms[a].denormalize(critics[a](torch.from_numpy(lo_n)).numpy())

            # Compute GAE per agent
            adv_by_agent: dict[str, np.ndarray] = {}
            ret_by_agent: dict[str, np.ndarray] = {}
            for a in agents:
                adv = np.zeros((rollout_len, num_envs), dtype=np.float32)
                gae = np.zeros(num_envs, dtype=np.float32)
                for t in reversed(range(rollout_len)):
                    non_done = 1.0 - buf_done[t]
                    next_v = last_vals[a] if t == rollout_len - 1 else buf_val[a][t + 1]
                    boot_v = non_done * next_v + (1.0 - non_done) * (1.0 - buf_term[t]) * buf_trunc_boot[a][t]
                    delta = buf_rew[t] + gamma * boot_v - buf_val[a][t]
                    gae = delta + gamma * gae_lambda * non_done * gae
                    adv[t] = gae
                ret_by_agent[a] = adv + buf_val[a]
                adv_by_agent[a] = (adv - adv.mean()) / (adv.std() + 1e-8)

            # Update value normalizers
            if is_centralized:
                shared_ret = ret_by_agent[agents[0]]
                val_norm.update(shared_ret)
                norm_shared_ret = val_norm.normalize(shared_ret).reshape(-1)
                flat_gs = torch.from_numpy(buf_gs.reshape(-1, spec.global_state_dim))
                flat_shared_ret = torch.from_numpy(norm_shared_ret)
            else:
                flat_norm_rets = {}
                for a in agents:
                    val_norms[a].update(ret_by_agent[a])
                    flat_norm_rets[a] = torch.from_numpy(val_norms[a].normalize(ret_by_agent[a]).reshape(-1))

            # PPO epochs
            N_total = rollout_len * num_envs
            mb_size = max(1, N_total // num_minibatches)

            if is_happo:
                # HAPPO: update centralized critic, then sequentially update actors in random order
                # weighting each agent's advantage by the cumulative importance ratio factor M.
                assert actors is not None
                for _ in range(ppo_epochs):
                    perm = np.random.permutation(N_total)
                    for start in range(0, N_total, mb_size):
                        mb = perm[start : start + mb_size]
                        v_pred = shared_critic(flat_gs[mb])
                        v_loss = nn.functional.huber_loss(v_pred, flat_shared_ret[mb], delta=10.0)
                        critic_opt.zero_grad()
                        v_loss.backward()
                        nn.utils.clip_grad_norm_(shared_critic.parameters(), 10.0)
                        critic_opt.step()

                factor = torch.ones(N_total, dtype=torch.float32)
                for a in np.random.permutation(agents):
                    a_obs_all = torch.from_numpy(buf_obs[a].reshape(-1, spec.obs_dims[a]))
                    a_act_all = torch.from_numpy(buf_act[a].reshape(-1, spec.action_dims[a]))
                    a_old_lp_all = torch.from_numpy(buf_lp[a].reshape(-1))
                    a_adv_all = torch.from_numpy(adv_by_agent[a].reshape(-1)) * factor

                    for _ in range(ppo_epochs):
                        perm = np.random.permutation(N_total)
                        for start in range(0, N_total, mb_size):
                            mb = perm[start : start + mb_size]
                            new_lp, ent = actors[a].evaluate(a_obs_all[mb], a_act_all[mb])
                            ratio = torch.exp((new_lp - a_old_lp_all[mb]).clamp(-20.0, 20.0))
                            s1 = ratio * a_adv_all[mb]
                            s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * a_adv_all[mb]
                            actor_loss = -torch.min(s1, s2).mean() - entropy_coef * ent.mean()

                            actor_opts[a].zero_grad()
                            actor_loss.backward()
                            nn.utils.clip_grad_norm_(actors[a].parameters(), 10.0)
                            actor_opts[a].step()

                    with torch.no_grad():
                        updated_lp, _ = actors[a].evaluate(a_obs_all, a_act_all)
                        agent_ratio = torch.exp((updated_lp - a_old_lp_all).clamp(-5.0, 5.0)).clamp(0.1, 10.0)
                        factor = (factor * agent_ratio).clamp(0.1, 10.0)

            elif share_params and shared_actor is not None and shared_actor_opt is not None:
                # Parameter-shared MAPPO/IPPO: concatenate all agents' transitions
                cat_obs = torch.from_numpy(
                    np.concatenate([buf_obs[a].reshape(-1, obs_buf_dim[a]) for a in agents], axis=0)
                )
                cat_act = torch.from_numpy(
                    np.concatenate([buf_act[a].reshape(-1, max_act_dim) for a in agents], axis=0)
                )
                cat_old_lp = torch.from_numpy(np.concatenate([buf_lp[a].reshape(-1) for a in agents], axis=0))
                cat_adv = torch.from_numpy(np.concatenate([adv_by_agent[a].reshape(-1) for a in agents], axis=0))
                N_shared = cat_obs.shape[0]
                mb_shared = max(1, N_shared // num_minibatches)

                for _ in range(ppo_epochs):
                    if is_centralized:
                        perm = np.random.permutation(N_total)
                        for start in range(0, N_total, mb_size):
                            mb = perm[start : start + mb_size]
                            v_pred = shared_critic(flat_gs[mb])
                            v_loss = nn.functional.huber_loss(v_pred, flat_shared_ret[mb], delta=10.0)
                            critic_opt.zero_grad()
                            v_loss.backward()
                            nn.utils.clip_grad_norm_(shared_critic.parameters(), 10.0)
                            critic_opt.step()
                    else:
                        perm = np.random.permutation(N_total)
                        for start in range(0, N_total, mb_size):
                            mb = perm[start : start + mb_size]
                            for a in agents:
                                b_obs_c = torch.from_numpy(buf_obs[a].reshape(-1, obs_buf_dim[a])[mb, : spec.obs_dims[a]])
                                v_pred = critics[a](b_obs_c)
                                v_loss = nn.functional.huber_loss(v_pred, flat_norm_rets[a][mb], delta=10.0)
                                critic_opts[a].zero_grad()
                                v_loss.backward()
                                nn.utils.clip_grad_norm_(critics[a].parameters(), 10.0)
                                critic_opts[a].step()

                    perm_s = np.random.permutation(N_shared)
                    for start in range(0, N_shared, mb_shared):
                        mb = perm_s[start : start + mb_shared]
                        new_lp, ent = shared_actor.evaluate(cat_obs[mb], cat_act[mb])
                        ratio = torch.exp((new_lp - cat_old_lp[mb]).clamp(-20.0, 20.0))
                        s1 = ratio * cat_adv[mb]
                        s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * cat_adv[mb]
                        actor_loss = -torch.min(s1, s2).mean() - entropy_coef * ent.mean()

                        shared_actor_opt.zero_grad()
                        actor_loss.backward()
                        nn.utils.clip_grad_norm_(shared_actor.parameters(), 10.0)
                        shared_actor_opt.step()

            else:
                # Standard per-agent MAPPO / IPPO
                assert actors is not None
                for _ in range(ppo_epochs):
                    perm = np.random.permutation(N_total)
                    for start in range(0, N_total, mb_size):
                        mb = perm[start : start + mb_size]

                        if is_centralized:
                            v_pred = shared_critic(flat_gs[mb])
                            v_loss = nn.functional.huber_loss(v_pred, flat_shared_ret[mb], delta=10.0)
                            critic_opt.zero_grad()
                            v_loss.backward()
                            nn.utils.clip_grad_norm_(shared_critic.parameters(), 10.0)
                            critic_opt.step()

                        for a in agents:
                            b_obs = torch.from_numpy(buf_obs[a].reshape(-1, spec.obs_dims[a])[mb])
                            b_act = torch.from_numpy(buf_act[a].reshape(-1, spec.action_dims[a])[mb])
                            b_old_lp = torch.from_numpy(buf_lp[a].reshape(-1)[mb])
                            b_adv = torch.from_numpy(adv_by_agent[a].reshape(-1)[mb])

                            new_lp, ent = actors[a].evaluate(b_obs, b_act)
                            ratio = torch.exp((new_lp - b_old_lp).clamp(-20.0, 20.0))
                            s1 = ratio * b_adv
                            s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
                            actor_loss = -torch.min(s1, s2).mean() - entropy_coef * ent.mean()

                            actor_opts[a].zero_grad()
                            actor_loss.backward()
                            nn.utils.clip_grad_norm_(actors[a].parameters(), 10.0)
                            actor_opts[a].step()

                            if not is_centralized:
                                v_pred = critics[a](b_obs)
                                v_loss = nn.functional.huber_loss(v_pred, flat_norm_rets[a][mb], delta=10.0)
                                critic_opts[a].zero_grad()
                                v_loss.backward()
                                nn.utils.clip_grad_norm_(critics[a].parameters(), 10.0)
                                critic_opts[a].step()

            if env_steps >= next_eval_step or update == num_updates:
                mean_r, std_r = eval_deterministic(
                    task_id,
                    actors,
                    obs_norms,
                    eval_seeds,
                    max_steps=eval_max_steps,
                    shared_actor=shared_actor,
                    shared_obs_norm=shared_obs_norm,
                )
                curve_pts.append((env_steps, mean_r, std_r))
                elapsed = time.perf_counter() - t0
                fps = env_steps / max(elapsed, 1e-6)
                print(
                    f"  [seed={seed}] step={env_steps}/{total_steps} ({fps:.0f} sps)  eval_return={mean_r:.1f} ± {std_r:.1f}",
                    flush=True,
                )
                next_eval_step = env_steps + eval_every
    finally:
        vec_env.close()

    if share_params and shared_actor is not None and shared_obs_norm is not None:
        exportable: Any = ExportableSharedActor(
            shared_actor.eval(), shared_obs_norm.mean, shared_obs_norm.var
        ).eval()
    else:
        assert actors is not None and obs_norms is not None
        exportable = {
            a: ExportableNormalizedActor(actors[a].eval(), obs_norms[a].mean, obs_norms[a].var).eval()
            for a in agents
        }
    return exportable, curve_pts


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Tuned vectorized IPPO / MAPPO / HAPPO trainer for MARL Arena")
    parser.add_argument("--algo", choices=["ippo", "mappo", "happo"], required=True)
    parser.add_argument("--share-params", action="store_true", help="Share one actor network across agents (with agent_id)")
    parser.add_argument("--task", default="halfcheetah-2x3")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--seeds", type=str, default="0,1,2", help="Comma-separated training seeds (one copy per seed)")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-len", type=int, default=500)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--ppo-epochs", type=int, default=5)
    parser.add_argument("--num-minibatches", type=int, default=2)
    parser.add_argument("--entropy-coef", type=float, default=0.005)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--eval-max-steps", type=int, default=1000)
    parser.add_argument("--tuning-mode", choices=["fixed_suite", "per_env"], default="fixed_suite")
    parser.add_argument("--name", type=str, default=None, help="Override method_name in meta.yaml")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    policies_dir = args.out / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{args.algo.upper()}{'-Shared' if args.share_params else ''}"
    print(
        f"Training {tag} on {args.task} | steps={args.total_steps:,} | "
        f"seeds={seeds} | num_envs={args.num_envs}",
        flush=True,
    )

    all_curves: list[list[tuple[int, float, float]]] = []
    for copy_idx, seed in enumerate(seeds):
        exportable, curve_pts = train_single_seed(
            algo=args.algo,
            task_id=args.task,
            seed=seed,
            total_steps=args.total_steps,
            num_envs=args.num_envs,
            rollout_len=args.rollout_len,
            hidden_dim=args.hidden_dim,
            lr=args.lr,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_eps=args.clip_eps,
            ppo_epochs=args.ppo_epochs,
            num_minibatches=args.num_minibatches,
            entropy_coef=args.entropy_coef,
            eval_every=args.eval_every,
            eval_episodes=args.eval_episodes,
            eval_max_steps=args.eval_max_steps,
            share_params=args.share_params,
        )
        if args.share_params:
            export_shared_onnx(exportable, task_id=args.task, out_dir=policies_dir, copy_idx=copy_idx, use_agent_id=True)
        else:
            export_per_agent_onnx(exportable, task_id=args.task, out_dir=policies_dir, copy_idx=copy_idx)
        all_curves.append(curve_pts)

    # Aggregate training curve across seeds
    curve = TrainingCurveLogger()
    min_len = min(len(c) for c in all_curves)
    for i in range(min_len):
        step = all_curves[0][i][0]
        means = [c[i][1] for c in all_curves]
        if len(means) > 1:
            curve.log(step=step, return_mean=float(np.mean(means)), return_std=float(np.std(means)))
        else:
            curve.log(step=step, return_mean=means[0], return_std=all_curves[0][i][2])
    curve.save(policies_dir / "training_curve.json")

    steps_label = f"{args.total_steps // 1_000_000}M" if args.total_steps >= 1_000_000 else f"{args.total_steps // 1_000}k"
    method_name = args.name or f"{tag}-{steps_label}"
    is_centralized = args.algo in ("mappo", "happo")
    notes_map = {
        "happo": "Sequential-update heterogeneous-agent PPO with centralized critic.",
        "mappo": (
            "Parameter-shared centralized critic PPO baseline."
            if args.share_params
            else "Centralized critic PPO baseline."
        ),
        "ippo": (
            "Parameter-shared independent PPO baseline."
            if args.share_params
            else "Independent PPO baseline."
        ),
    }
    meta = {
        "method_name": method_name,
        "info_class": "CTDE" if is_centralized else "IL",
        "parameter_sharing": bool(args.share_params),
        "declared_training_steps": int(args.total_steps),
        "privileged_obs": "global_state" if is_centralized else "none",
        "privileged_reward": "centralized",
        "critic_type": "centralized_asym_ac" if is_centralized else "independent",
        "communication": "none",
        "regime": "on_policy",
        "tuning_mode": args.tuning_mode,
        "hyperparams": {
            "lr": args.lr,
            "hidden_dim": args.hidden_dim,
            "num_envs": args.num_envs,
            "rollout_len": args.rollout_len,
            "ppo_epochs": args.ppo_epochs,
            "num_minibatches": args.num_minibatches,
            "clip_eps": args.clip_eps,
            "entropy_coef": args.entropy_coef,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
        },
        "code_link": "examples/train_ppo.py",
        "track": "track1",
        "notes": notes_map[args.algo],
    }
    meta_path = args.out / "meta.yaml"
    meta_path.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    print(f"\nDone! Exported {len(seeds)} copies to {policies_dir}")
    print(f"Validate: uv run marl-arena check {policies_dir} --task {args.task}")
    print(f"Record:   uv run marl-arena record {policies_dir} --task {args.task} --meta {meta_path}")


if __name__ == "__main__":
    main()
