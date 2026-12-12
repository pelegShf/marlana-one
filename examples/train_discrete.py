"""Discrete-action cooperative MARL trainer for MARLana One (QMIX, VDN, IQL, MAPPO, IPPO).

Tuned for sparse-reward discrete cooperative tasks like Level-Based Foraging (EPyMARL recipe):
  - Vectorized parallel environments (in-process batch for fast pure-Python gridworlds)
  - Orthogonal initialization + LayerNorm + annealed entropy (for PPO)
  - Multi-step (n-step) returns + Double-DQN + Huber loss (for QMIX / VDN / IQL)
  - Optional parameter sharing with one-hot agent_id (`--share-params`)

Exported ONNX models output float32 action Q-values / logits of shape (1, n_actions);
the MARLana One evaluator selects argmax per agent deterministically.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from marl_arena.curves import TrainingCurveLogger
from marl_arena.export import export_per_agent_onnx, export_shared_onnx
from marl_arena.tasks import get_task, make_env


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------


def _ortho(in_d: int, out_d: int, gain: float = np.sqrt(2)) -> nn.Linear:
    layer = nn.Linear(in_d, out_d)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class DiscreteMLP(nn.Module):
    """Per-agent discrete Q-network or Categorical policy logit network."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho(obs_dim, hidden_dim),
            nn.ReLU(),
            _ortho(hidden_dim, hidden_dim),
            nn.ReLU(),
            _ortho(hidden_dim, n_actions, gain=0.01),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs * 0.125)


class SharedDiscreteMLP(nn.Module):
    """Parameter-shared discrete network taking (obs, agent_id)."""

    def __init__(self, obs_dim: int, n_agents: int, n_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        in_dim = obs_dim + n_agents
        self.net = nn.Sequential(
            _ortho(in_dim, hidden_dim),
            nn.ReLU(),
            _ortho(hidden_dim, hidden_dim),
            nn.ReLU(),
            _ortho(hidden_dim, n_actions, gain=0.01),
        )

    def forward(self, obs: torch.Tensor, agent_id: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs * 0.125, agent_id], dim=-1))


class ValueMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho(in_dim, hidden_dim),
            nn.ReLU(),
            _ortho(hidden_dim, hidden_dim),
            nn.ReLU(),
            _ortho(hidden_dim, 1, gain=1.0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x * 0.125).squeeze(-1)


class QMixNetwork(nn.Module):
    """Monotonic QMIX hypernetwork mixer Q_tot(Q_1..Q_n; s) (Rashid et al., ICML 2018)."""

    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 32) -> None:
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_agents * embed_dim),
        )
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, embed_dim),
        )
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, agent_qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        bs = agent_qs.shape[0]
        w1 = torch.abs(self.hyper_w1(state)).view(bs, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(bs, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), w1) + b1)
        w2 = torch.abs(self.hyper_w2(state)).view(bs, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(bs, 1, 1)
        return (torch.bmm(hidden, w2) + b2).view(bs)


class NStepReplayBuffer:
    """Replay buffer storing n-step discounted transitions for sparse-reward QMIX/VDN/IQL."""

    def __init__(self, capacity: int, agents: list[str], obs_dims: dict[str, int], gs_dim: int) -> None:
        self.capacity = capacity
        self.agents = agents
        self.ptr = 0
        self.size = 0
        self.obs = {a: np.zeros((capacity, obs_dims[a]), dtype=np.float32) for a in agents}
        self.next_obs = {a: np.zeros((capacity, obs_dims[a]), dtype=np.float32) for a in agents}
        self.act = {a: np.zeros((capacity,), dtype=np.int64) for a in agents}
        self.gs = np.zeros((capacity, gs_dim), dtype=np.float32)
        self.next_gs = np.zeros((capacity, gs_dim), dtype=np.float32)
        self.rew = np.zeros((capacity,), dtype=np.float32)
        self.term = np.zeros((capacity,), dtype=np.float32)
        self.gamma_pow = np.zeros((capacity,), dtype=np.float32)

    def add(
        self,
        obs: dict[str, np.ndarray],
        gs: np.ndarray,
        act: dict[str, int],
        rew: float,
        next_obs: dict[str, np.ndarray],
        next_gs: np.ndarray,
        terminated: bool,
        gamma_pow: float,
    ) -> None:
        i = self.ptr
        for a in self.agents:
            self.obs[a][i] = obs[a]
            self.next_obs[a][i] = next_obs[a]
            self.act[a][i] = act[a]
        self.gs[i] = gs
        self.next_gs[i] = next_gs
        self.rew[i] = rew
        self.term[i] = float(terminated)
        self.gamma_pow[i] = float(gamma_pow)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, Any]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return {
            "obs": {a: torch.from_numpy(self.obs[a][idx]) for a in self.agents},
            "next_obs": {a: torch.from_numpy(self.next_obs[a][idx]) for a in self.agents},
            "act": {a: torch.from_numpy(self.act[a][idx]) for a in self.agents},
            "gs": torch.from_numpy(self.gs[idx]),
            "next_gs": torch.from_numpy(self.next_gs[idx]),
            "rew": torch.from_numpy(self.rew[idx]),
            "term": torch.from_numpy(self.term[idx]),
            "gamma_pow": torch.from_numpy(self.gamma_pow[idx]),
        }


def _soft_update(src: nn.Module, tgt: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for sp, tp in zip(src.parameters(), tgt.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


# ---------------------------------------------------------------------------
# Deterministic evaluation
# ---------------------------------------------------------------------------


def eval_discrete(
    task_id: str,
    nets: dict[str, DiscreteMLP] | None,
    seeds: tuple[int, ...],
    *,
    shared_net: SharedDiscreteMLP | None = None,
) -> tuple[float, float]:
    env = make_env(task_id)
    agents = list(env.spec.agents)
    n_agents = len(agents)
    returns: list[float] = []
    try:
        for s in seeds:
            obs, _ = env.reset(seed=s)
            ep_ret = 0.0
            for _ in range(env.spec.max_episode_steps):
                actions = {}
                with torch.no_grad():
                    if shared_net is not None:
                        for idx, a in enumerate(agents):
                            aid = torch.zeros(1, n_agents, dtype=torch.float32)
                            aid[0, idx] = 1.0
                            logits = shared_net(torch.from_numpy(obs[a]).unsqueeze(0), aid).squeeze(0).numpy()
                            actions[a] = logits.astype(np.float32)
                    else:
                        assert nets is not None
                        for a, net in nets.items():
                            logits = net(torch.from_numpy(obs[a]).unsqueeze(0)).squeeze(0).numpy()
                            actions[a] = logits.astype(np.float32)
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
# Value-based trainer: QMIX / VDN / IQL (n-step Double-DQN)
# ---------------------------------------------------------------------------


def train_value_based(
    *,
    algo: str,
    task_id: str,
    seed: int,
    total_steps: int,
    hidden_dim: int,
    lr: float,
    gamma: float,
    tau: float,
    n_step: int,
    batch_size: int,
    buffer_size: int,
    learning_starts: int,
    train_freq: int,
    eps_start: float,
    eps_end: float,
    eps_decay_frac: float,
    eval_every: int,
    eval_episodes: int,
    share_params: bool = False,
) -> tuple[Any, list[tuple[int, float, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    spec = get_task(task_id)
    agents = list(spec.agents)
    n_agents = len(agents)
    obs_dim = spec.obs_dims[agents[0]]
    act_dim = spec.action_dims[agents[0]]

    if share_params:
        shared_q: SharedDiscreteMLP | None = SharedDiscreteMLP(obs_dim, n_agents, act_dim, hidden_dim=hidden_dim)
        tgt_shared_q: SharedDiscreteMLP | None = copy.deepcopy(shared_q)
        q_nets = None
        tgt_nets = None
        params = list(shared_q.parameters())
    else:
        shared_q = None
        tgt_shared_q = None
        q_nets = {a: DiscreteMLP(spec.obs_dims[a], spec.action_dims[a], hidden_dim=hidden_dim) for a in agents}
        tgt_nets = {a: copy.deepcopy(q_nets[a]) for a in agents}
        params = [p for a in agents for p in q_nets[a].parameters()]

    mixer = QMixNetwork(n_agents, spec.global_state_dim, embed_dim=32) if algo == "qmix" else None
    tgt_mixer = copy.deepcopy(mixer) if mixer is not None else None
    if mixer is not None:
        params += list(mixer.parameters())
    opt = torch.optim.Adam(params, lr=lr)

    buf = NStepReplayBuffer(buffer_size, agents, spec.obs_dims, spec.global_state_dim)
    env = make_env(task_id)
    eval_seeds = spec.public_seeds[:eval_episodes]
    curve_pts: list[tuple[int, float, float]] = []

    m0, s0 = eval_discrete(task_id, q_nets, eval_seeds, shared_net=shared_q)
    curve_pts.append((0, m0, s0))
    print(f"  [seed={seed}] step=0/{total_steps}  eval_return={m0:.3f} ± {s0:.3f}", flush=True)

    ep_seed = seed * 1000
    obs, gs = env.reset(seed=ep_seed)
    decay_steps = max(1, int(total_steps * eps_decay_frac))
    ep_traj: list[tuple[dict[str, np.ndarray], np.ndarray, dict[str, int], float, dict[str, np.ndarray], np.ndarray, bool]] = []
    t0 = time.perf_counter()

    # Precomputed one-hot agent IDs
    aid_eye = torch.eye(n_agents, dtype=torch.float32)

    def flush_traj(traj: list[Any]) -> None:
        L = len(traj)
        for i in range(L):
            R = 0.0
            gp = 1.0
            end_j = min(i + n_step, L)
            term_flag = False
            for j in range(i, end_j):
                R += gp * traj[j][3]
                gp *= gamma
                if traj[j][6]:
                    term_flag = True
                    end_j = j + 1
                    break
            o0, gs0, a0 = traj[i][0], traj[i][1], traj[i][2]
            no, ngs = traj[end_j - 1][4], traj[end_j - 1][5]
            buf.add(o0, gs0, a0, R, no, ngs, term_flag, gp)

    try:
        for step_idx in range(1, total_steps + 1):
            eps = max(eps_end, eps_start - (eps_start - eps_end) * (step_idx / decay_steps))
            act_idx: dict[str, int] = {}
            env_act: dict[str, np.ndarray] = {}
            for idx, a in enumerate(agents):
                if np.random.rand() < eps:
                    ai = int(np.random.randint(0, spec.action_dims[a]))
                else:
                    with torch.no_grad():
                        o_t = torch.from_numpy(obs[a]).unsqueeze(0)
                        if shared_q is not None:
                            ai = int(shared_q(o_t, aid_eye[idx : idx + 1]).argmax(dim=-1).item())
                        else:
                            assert q_nets is not None
                            ai = int(q_nets[a](o_t).argmax(dim=-1).item())
                act_idx[a] = ai
                oh = np.zeros(spec.action_dims[a], dtype=np.float32)
                oh[ai] = 1.0
                env_act[a] = oh

            res = env.step(env_act)
            ep_traj.append((obs, gs, act_idx, res.team_reward, res.obs, res.global_state, res.terminated))
            if res.done:
                flush_traj(ep_traj)
                ep_traj = []
                ep_seed += 1
                obs, gs = env.reset(seed=ep_seed)
            else:
                obs, gs = res.obs, res.global_state

            if step_idx > learning_starts and step_idx % train_freq == 0 and buf.size >= batch_size:
                b = buf.sample(batch_size)
                b_obs, b_next_obs, b_act = b["obs"], b["next_obs"], b["act"]
                b_gs, b_next_gs, b_rew, b_term, b_gp = b["gs"], b["next_gs"], b["rew"], b["term"], b["gamma_pow"]

                chosen_qs = []
                next_qs = []
                for idx, a in enumerate(agents):
                    if shared_q is not None and tgt_shared_q is not None:
                        aid_b = aid_eye[idx : idx + 1].expand(batch_size, -1)
                        cq = shared_q(b_obs[a], aid_b).gather(1, b_act[a].unsqueeze(1)).squeeze(1)
                        with torch.no_grad():
                            ba = shared_q(b_next_obs[a], aid_b).argmax(dim=-1, keepdim=True)
                            nq = tgt_shared_q(b_next_obs[a], aid_b).gather(1, ba).squeeze(1)
                    else:
                        assert q_nets is not None and tgt_nets is not None
                        cq = q_nets[a](b_obs[a]).gather(1, b_act[a].unsqueeze(1)).squeeze(1)
                        with torch.no_grad():
                            ba = q_nets[a](b_next_obs[a]).argmax(dim=-1, keepdim=True)
                            nq = tgt_nets[a](b_next_obs[a]).gather(1, ba).squeeze(1)
                    chosen_qs.append(cq)
                    next_qs.append(nq)

                if algo == "qmix":
                    assert mixer is not None and tgt_mixer is not None
                    q_tot = mixer(torch.stack(chosen_qs, dim=-1), b_gs)
                    with torch.no_grad():
                        next_q_tot = tgt_mixer(torch.stack(next_qs, dim=-1), b_next_gs)
                        target = b_rew + b_gp * (1.0 - b_term) * next_q_tot
                    loss = F.huber_loss(q_tot, target, delta=10.0)
                elif algo == "vdn":
                    q_tot = torch.stack(chosen_qs, dim=-1).sum(dim=-1)
                    with torch.no_grad():
                        next_q_tot = torch.stack(next_qs, dim=-1).sum(dim=-1)
                        target = b_rew + b_gp * (1.0 - b_term) * next_q_tot
                    loss = F.huber_loss(q_tot, target, delta=10.0)
                else:
                    loss = sum(
                        F.huber_loss(chosen_qs[i], b_rew + b_gp * (1.0 - b_term) * next_qs[i], delta=10.0)
                        for i in range(n_agents)
                    ) / n_agents

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 10.0)
                opt.step()

                if shared_q is not None and tgt_shared_q is not None:
                    _soft_update(shared_q, tgt_shared_q, tau)
                else:
                    assert q_nets is not None and tgt_nets is not None
                    for a in agents:
                        _soft_update(q_nets[a], tgt_nets[a], tau)
                if mixer is not None and tgt_mixer is not None:
                    _soft_update(mixer, tgt_mixer, tau)

            if step_idx % eval_every == 0 or step_idx == total_steps:
                mr, sr = eval_discrete(task_id, q_nets, eval_seeds, shared_net=shared_q)
                curve_pts.append((step_idx, mr, sr))
                sps = step_idx / max(time.perf_counter() - t0, 1e-6)
                print(
                    f"  [seed={seed}] step={step_idx}/{total_steps} ({sps:.0f} sps, eps={eps:.2f})  eval_return={mr:.3f} ± {sr:.3f}",
                    flush=True,
                )
    finally:
        env.close()

    if shared_q is not None:
        return shared_q.eval(), curve_pts
    assert q_nets is not None
    return {a: q_nets[a].eval() for a in agents}, curve_pts


# ---------------------------------------------------------------------------
# Vectorized On-policy trainer: Discrete MAPPO / IPPO
# ---------------------------------------------------------------------------


def train_discrete_ppo(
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
    entropy_start: float,
    entropy_end: float,
    eval_every: int,
    eval_episodes: int,
    share_params: bool = False,
) -> tuple[Any, list[tuple[int, float, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    spec = get_task(task_id)
    agents = list(spec.agents)
    n_agents = len(agents)
    obs_dim = spec.obs_dims[agents[0]]
    act_dim = spec.action_dims[agents[0]]
    is_mappo = algo == "mappo"

    if share_params:
        shared_actor: SharedDiscreteMLP | None = SharedDiscreteMLP(obs_dim, n_agents, act_dim, hidden_dim=hidden_dim)
        shared_actor_opt: torch.optim.Adam | None = torch.optim.Adam(shared_actor.parameters(), lr=lr, eps=1e-5)
        actors = None
        actor_opts = {}
    else:
        shared_actor = None
        shared_actor_opt = None
        actors = {a: DiscreteMLP(spec.obs_dims[a], spec.action_dims[a], hidden_dim=hidden_dim) for a in agents}
        actor_opts = {a: torch.optim.Adam(actors[a].parameters(), lr=lr, eps=1e-5) for a in agents}

    if is_mappo:
        critic = ValueMLP(spec.global_state_dim, hidden_dim=hidden_dim)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=lr, eps=1e-5)
        critics = None
        critic_opts = {}
    else:
        critic = None
        critic_opt = None
        critics = {a: ValueMLP(spec.obs_dims[a], hidden_dim=hidden_dim) for a in agents}
        critic_opts = {a: torch.optim.Adam(critics[a].parameters(), lr=lr, eps=1e-5) for a in agents}

    envs = [make_env(task_id) for _ in range(num_envs)]
    ep_seeds = [seed * 10000 + i * 100 for i in range(num_envs)]
    obs_list = []
    gs_list = []
    for i, e in enumerate(envs):
        o, g = e.reset(seed=ep_seeds[i])
        obs_list.append(o)
        gs_list.append(g)

    eval_seeds = spec.public_seeds[:eval_episodes]
    curve_pts: list[tuple[int, float, float]] = []
    m0, s0 = eval_discrete(task_id, actors, eval_seeds, shared_net=shared_actor)
    curve_pts.append((0, m0, s0))
    print(f"  [seed={seed}] step=0/{total_steps}  eval_return={m0:.3f} ± {s0:.3f}", flush=True)

    aid_eye = torch.eye(n_agents, dtype=torch.float32)
    env_steps = 0
    next_eval = eval_every
    t0 = time.perf_counter()

    try:
        while env_steps < total_steps:
            frac = min(1.0, env_steps / max(1, total_steps))
            ent_coef = entropy_start + (entropy_end - entropy_start) * frac

            b_obs = {a: np.zeros((rollout_len, num_envs, spec.obs_dims[a]), dtype=np.float32) for a in agents}
            b_act = {a: np.zeros((rollout_len, num_envs), dtype=np.int64) for a in agents}
            b_lp = {a: np.zeros((rollout_len, num_envs), dtype=np.float32) for a in agents}
            b_val = {a: np.zeros((rollout_len, num_envs), dtype=np.float32) for a in agents}
            b_gs = np.zeros((rollout_len, num_envs, spec.global_state_dim), dtype=np.float32)
            b_rew = np.zeros((rollout_len, num_envs), dtype=np.float32)
            b_done = np.zeros((rollout_len, num_envs), dtype=np.float32)

            for t in range(rollout_len):
                gs_arr = np.stack(gs_list, axis=0)
                b_gs[t] = gs_arr
                act_idx_batch: dict[str, np.ndarray] = {}

                with torch.no_grad():
                    v_shared = critic(torch.from_numpy(gs_arr)).numpy() if is_mappo and critic is not None else None
                    for idx, a in enumerate(agents):
                        oa = np.stack([obs_list[i][a] for i in range(num_envs)], axis=0)
                        b_obs[a][t] = oa
                        o_t = torch.from_numpy(oa)
                        if shared_actor is not None:
                            logits = shared_actor(o_t, aid_eye[idx : idx + 1].expand(num_envs, -1))
                        else:
                            assert actors is not None
                            logits = actors[a](o_t)
                        dist = torch.distributions.Categorical(logits=logits)
                        act_t = dist.sample()
                        act_idx_batch[a] = act_t.numpy()
                        b_act[a][t] = act_idx_batch[a]
                        b_lp[a][t] = dist.log_prob(act_t).numpy()
                        b_val[a][t] = v_shared if is_mappo else critics[a](o_t).numpy()  # type: ignore[index]

                for i, e in enumerate(envs):
                    e_act = {}
                    for a in agents:
                        oh = np.zeros(spec.action_dims[a], dtype=np.float32)
                        oh[int(act_idx_batch[a][i])] = 1.0
                        e_act[a] = oh
                    res = e.step(e_act)
                    b_rew[t, i] = res.team_reward
                    b_done[t, i] = float(res.done)
                    if res.done:
                        ep_seeds[i] += 1
                        obs_list[i], gs_list[i] = e.reset(seed=ep_seeds[i])
                    else:
                        obs_list[i], gs_list[i] = res.obs, res.global_state
                env_steps += num_envs

            with torch.no_grad():
                last_gs = np.stack(gs_list, axis=0)
                last_v_shared = critic(torch.from_numpy(last_gs)).numpy() if is_mappo and critic is not None else None
                last_vals = {}
                for a in agents:
                    if is_mappo:
                        last_vals[a] = last_v_shared
                    else:
                        oa = np.stack([obs_list[i][a] for i in range(num_envs)], axis=0)
                        last_vals[a] = critics[a](torch.from_numpy(oa)).numpy()  # type: ignore[index]

            adv_by_a: dict[str, torch.Tensor] = {}
            ret_by_a: dict[str, torch.Tensor] = {}
            for a in agents:
                adv = np.zeros((rollout_len, num_envs), dtype=np.float32)
                gae = np.zeros(num_envs, dtype=np.float32)
                for t in reversed(range(rollout_len)):
                    non_done = 1.0 - b_done[t]
                    next_v = last_vals[a] if t == rollout_len - 1 else b_val[a][t + 1]
                    delta = b_rew[t] + gamma * non_done * next_v - b_val[a][t]
                    gae = delta + gamma * gae_lambda * non_done * gae
                    adv[t] = gae
                ret = adv + b_val[a]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                adv_by_a[a] = torch.from_numpy(adv.reshape(-1))
                ret_by_a[a] = torch.from_numpy(ret.reshape(-1))

            N = rollout_len * num_envs
            mb_size = max(128, N // 4)
            t_gs = torch.from_numpy(b_gs.reshape(-1, spec.global_state_dim))

            for _ in range(ppo_epochs):
                perm = np.random.permutation(N)
                for start in range(0, N, mb_size):
                    mb = perm[start : start + mb_size]
                    if is_mappo and critic is not None and critic_opt is not None:
                        v_loss = F.huber_loss(critic(t_gs[mb]), ret_by_a[agents[0]][mb], delta=10.0)
                        critic_opt.zero_grad()
                        v_loss.backward()
                        nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                        critic_opt.step()

                    if shared_actor is not None and shared_actor_opt is not None:
                        all_loss = torch.tensor(0.0)
                        for idx, a in enumerate(agents):
                            o_mb = torch.from_numpy(b_obs[a].reshape(-1, spec.obs_dims[a])[mb])
                            a_mb = torch.from_numpy(b_act[a].reshape(-1)[mb])
                            old_lp_mb = torch.from_numpy(b_lp[a].reshape(-1)[mb])
                            adv_mb = adv_by_a[a][mb]
                            aid_mb = aid_eye[idx : idx + 1].expand(len(mb), -1)
                            dist = torch.distributions.Categorical(logits=shared_actor(o_mb, aid_mb))
                            new_lp = dist.log_prob(a_mb)
                            ratio = torch.exp((new_lp - old_lp_mb).clamp(-20.0, 20.0))
                            s1 = ratio * adv_mb
                            s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_mb
                            all_loss = all_loss + (-torch.min(s1, s2).mean() - ent_coef * dist.entropy().mean()) / n_agents

                            if not is_mappo and critics is not None:
                                v_loss = F.huber_loss(critics[a](o_mb), ret_by_a[a][mb], delta=10.0)
                                critic_opts[a].zero_grad()
                                v_loss.backward()
                                nn.utils.clip_grad_norm_(critics[a].parameters(), 10.0)
                                critic_opts[a].step()

                        shared_actor_opt.zero_grad()
                        all_loss.backward()
                        nn.utils.clip_grad_norm_(shared_actor.parameters(), 10.0)
                        shared_actor_opt.step()
                    else:
                        assert actors is not None
                        for a in agents:
                            o_mb = torch.from_numpy(b_obs[a].reshape(-1, spec.obs_dims[a])[mb])
                            a_mb = torch.from_numpy(b_act[a].reshape(-1)[mb])
                            old_lp_mb = torch.from_numpy(b_lp[a].reshape(-1)[mb])
                            adv_mb = adv_by_a[a][mb]
                            dist = torch.distributions.Categorical(logits=actors[a](o_mb))
                            new_lp = dist.log_prob(a_mb)
                            ratio = torch.exp((new_lp - old_lp_mb).clamp(-20.0, 20.0))
                            s1 = ratio * adv_mb
                            s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_mb
                            loss = -torch.min(s1, s2).mean() - ent_coef * dist.entropy().mean()
                            actor_opts[a].zero_grad()
                            loss.backward()
                            nn.utils.clip_grad_norm_(actors[a].parameters(), 10.0)
                            actor_opts[a].step()

                            if not is_mappo and critics is not None:
                                v_loss = F.huber_loss(critics[a](o_mb), ret_by_a[a][mb], delta=10.0)
                                critic_opts[a].zero_grad()
                                v_loss.backward()
                                nn.utils.clip_grad_norm_(critics[a].parameters(), 10.0)
                                critic_opts[a].step()

            if env_steps >= next_eval or env_steps >= total_steps:
                mr, sr = eval_discrete(task_id, actors, eval_seeds, shared_net=shared_actor)
                curve_pts.append((env_steps, mr, sr))
                sps = env_steps / max(time.perf_counter() - t0, 1e-6)
                print(
                    f"  [seed={seed}] step={env_steps}/{total_steps} ({sps:.0f} sps, ent={ent_coef:.3f})  eval_return={mr:.3f} ± {sr:.3f}",
                    flush=True,
                )
                next_eval = env_steps + eval_every
    finally:
        for e in envs:
            e.close()

    if shared_actor is not None:
        return shared_actor.eval(), curve_pts
    assert actors is not None
    return {a: actors[a].eval() for a in agents}, curve_pts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Discrete cooperative MARL trainer (QMIX, VDN, IQL, MAPPO, IPPO)")
    parser.add_argument("--algo", choices=["qmix", "vdn", "iql", "mappo", "ippo"], required=True)
    parser.add_argument("--share-params", action="store_true", help="Share network across agents with one-hot agent_id")
    parser.add_argument("--task", default="lbf-8x8-2p-2f-coop")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-len", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--n-step", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument("--train-freq", type=int, default=4)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--eps-decay-frac", type=float, default=0.5)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--entropy-start", type=float, default=0.05)
    parser.add_argument("--entropy-end", type=float, default=0.005)
    parser.add_argument("--eval-every", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--tuning-mode", choices=["fixed_suite", "per_env"], default="fixed_suite")
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    policies_dir = args.out / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)

    is_off_policy = args.algo in ("qmix", "vdn", "iql")
    tag = f"{args.algo.upper()}{'-Shared' if args.share_params else ''}"
    print(f"Training discrete {tag} on {args.task} | steps={args.total_steps:,} | seeds={seeds}", flush=True)

    all_curves: list[list[tuple[int, float, float]]] = []
    for copy_idx, seed in enumerate(seeds):
        if is_off_policy:
            exportable, pts = train_value_based(
                algo=args.algo,
                task_id=args.task,
                seed=seed,
                total_steps=args.total_steps,
                hidden_dim=args.hidden_dim,
                lr=args.lr,
                gamma=args.gamma,
                tau=args.tau,
                n_step=args.n_step,
                batch_size=args.batch_size,
                buffer_size=args.buffer_size,
                learning_starts=args.learning_starts,
                train_freq=args.train_freq,
                eps_start=args.eps_start,
                eps_end=args.eps_end,
                eps_decay_frac=args.eps_decay_frac,
                eval_every=args.eval_every,
                eval_episodes=args.eval_episodes,
                share_params=args.share_params,
            )
        else:
            exportable, pts = train_discrete_ppo(
                algo=args.algo,
                task_id=args.task,
                seed=seed,
                total_steps=args.total_steps,
                num_envs=args.num_envs,
                rollout_len=args.rollout_len,
                hidden_dim=args.hidden_dim,
                lr=args.lr,
                gamma=args.gamma,
                gae_lambda=0.95,
                clip_eps=args.clip_eps,
                ppo_epochs=args.ppo_epochs,
                entropy_start=args.entropy_start,
                entropy_end=args.entropy_end,
                eval_every=args.eval_every,
                eval_episodes=args.eval_episodes,
                share_params=args.share_params,
            )
        if args.share_params:
            export_shared_onnx(exportable, task_id=args.task, out_dir=policies_dir, copy_idx=copy_idx, use_agent_id=True)
        else:
            export_per_agent_onnx(exportable, task_id=args.task, out_dir=policies_dir, copy_idx=copy_idx)
        all_curves.append(pts)

    curve = TrainingCurveLogger()
    min_len = min(len(c) for c in all_curves)
    for i in range(min_len):
        step = all_curves[0][i][0]
        means = [c[i][1] for c in all_curves]
        curve.log(
            step=step,
            return_mean=float(np.mean(means)),
            return_std=float(np.std(means)) if len(means) > 1 else all_curves[0][i][2],
        )
    curve.save(policies_dir / "training_curve.json")

    steps_label = f"{args.total_steps // 1_000_000}M" if args.total_steps >= 1_000_000 else f"{args.total_steps // 1_000}k"
    method_name = args.name or f"{tag}-{steps_label}"

    info_class = "IL" if args.algo in ("iql", "ippo") else "CTDE"
    critic_map = {
        "qmix": "value_mixing",
        "vdn": "value_mixing",
        "iql": "independent",
        "mappo": "centralized_asym_ac",
        "ippo": "independent",
    }
    priv_obs = "global_state" if args.algo in ("qmix", "mappo") else "none"
    notes_map = {
        "qmix": "Monotonic QMIX value mixing with n-step Double-DQN.",
        "vdn": "Additive Value-Decomposition Network (VDN) with n-step Double-DQN.",
        "iql": "Independent n-step Double-DQN baseline.",
        "mappo": "Vectorized discrete Categorical MAPPO with centralized critic.",
        "ippo": "Vectorized discrete Categorical Independent PPO baseline.",
    }
    hp = {"lr": args.lr, "hidden_dim": args.hidden_dim, "gamma": args.gamma, "share_params": args.share_params}
    if is_off_policy:
        hp.update({"n_step": args.n_step, "batch_size": args.batch_size, "buffer_size": args.buffer_size, "tau": args.tau, "train_freq": args.train_freq})
    else:
        hp.update({"num_envs": args.num_envs, "rollout_len": args.rollout_len, "ppo_epochs": args.ppo_epochs, "clip_eps": args.clip_eps, "entropy_start": args.entropy_start})

    meta = {
        "method_name": method_name,
        "info_class": info_class,
        "parameter_sharing": bool(args.share_params),
        "declared_training_steps": int(args.total_steps),
        "privileged_obs": priv_obs,
        "privileged_reward": "centralized",
        "critic_type": critic_map[args.algo],
        "communication": "none",
        "regime": "off_policy" if is_off_policy else "on_policy",
        "tuning_mode": args.tuning_mode,
        "hyperparams": hp,
        "code_link": "examples/train_discrete.py",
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
