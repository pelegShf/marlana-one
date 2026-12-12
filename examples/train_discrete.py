"""Discrete-action cooperative MARL trainer for MARLana One (QMIX, VDN, IQL, MAPPO, IPPO).

Supports discrete tasks (e.g. Level-Based Foraging `lbf-8x8-2p-2f-coop`, `lbf-8x8-3p-3f`).
Exported ONNX models output float32 action Q-values / logits of shape (1, n_actions);
the MARLana One evaluator selects argmax per agent deterministically.

Usage:
    uv run python examples/train_discrete.py --algo qmix  --task lbf-8x8-2p-2f-coop --total-steps 100000 --seeds 0,1,2 --out policies_local/lbf2p_qmix
    uv run python examples/train_discrete.py --algo vdn   --task lbf-8x8-2p-2f-coop --total-steps 100000 --seeds 0,1,2 --out policies_local/lbf2p_vdn
    uv run python examples/train_discrete.py --algo iql   --task lbf-8x8-2p-2f-coop --total-steps 100000 --seeds 0,1,2 --out policies_local/lbf2p_iql
    uv run python examples/train_discrete.py --algo mappo --task lbf-8x8-2p-2f-coop --total-steps 200000 --seeds 0,1,2 --out policies_local/lbf2p_mappo
    uv run python examples/train_discrete.py --algo ippo  --task lbf-8x8-2p-2f-coop --total-steps 200000 --seeds 0,1,2 --out policies_local/lbf2p_ippo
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
from marl_arena.export import export_per_agent_onnx
from marl_arena.tasks import get_task, make_env


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------


class DiscreteMLP(nn.Module):
    """Per-agent discrete Q-network or Categorical policy logit network."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class ValueMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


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


class DiscreteReplayBuffer:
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

    def add(
        self,
        obs: dict[str, np.ndarray],
        gs: np.ndarray,
        act: dict[str, int],
        rew: float,
        next_obs: dict[str, np.ndarray],
        next_gs: np.ndarray,
        terminated: bool,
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
    nets: dict[str, DiscreteMLP],
    seeds: tuple[int, ...],
) -> tuple[float, float]:
    env = make_env(task_id)
    returns: list[float] = []
    try:
        for s in seeds:
            obs, _ = env.reset(seed=s)
            ep_ret = 0.0
            for _ in range(env.spec.max_episode_steps):
                actions = {}
                with torch.no_grad():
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
# Value-based trainer: QMIX / VDN / IQL (Double-DQN with soft target updates)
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
    batch_size: int,
    buffer_size: int,
    learning_starts: int,
    train_freq: int,
    eps_start: float,
    eps_end: float,
    eps_decay_frac: float,
    eval_every: int,
    eval_episodes: int,
) -> tuple[dict[str, DiscreteMLP], list[tuple[int, float, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    spec = get_task(task_id)
    agents = list(spec.agents)

    q_nets = {a: DiscreteMLP(spec.obs_dims[a], spec.action_dims[a], hidden_dim=hidden_dim) for a in agents}
    tgt_nets = {a: copy.deepcopy(q_nets[a]) for a in agents}

    mixer = QMixNetwork(len(agents), spec.global_state_dim, embed_dim=32) if algo == "qmix" else None
    tgt_mixer = copy.deepcopy(mixer) if mixer is not None else None

    params = [p for a in agents for p in q_nets[a].parameters()]
    if mixer is not None:
        params += list(mixer.parameters())
    opt = torch.optim.Adam(params, lr=lr)

    buf = DiscreteReplayBuffer(buffer_size, agents, spec.obs_dims, spec.global_state_dim)
    env = make_env(task_id)
    eval_seeds = spec.public_seeds[:eval_episodes]
    curve_pts: list[tuple[int, float, float]] = []

    m0, s0 = eval_discrete(task_id, q_nets, eval_seeds)
    curve_pts.append((0, m0, s0))
    print(f"  [seed={seed}] step=0/{total_steps}  eval_return={m0:.3f} ± {s0:.3f}", flush=True)

    ep_seed = seed * 1000
    obs, gs = env.reset(seed=ep_seed)
    decay_steps = max(1, int(total_steps * eps_decay_frac))
    t0 = time.perf_counter()

    try:
        for step_idx in range(1, total_steps + 1):
            eps = max(eps_end, eps_start - (eps_start - eps_end) * (step_idx / decay_steps))
            act_idx: dict[str, int] = {}
            env_act: dict[str, np.ndarray] = {}
            for a in agents:
                if np.random.rand() < eps:
                    ai = int(np.random.randint(0, spec.action_dims[a]))
                else:
                    with torch.no_grad():
                        ai = int(q_nets[a](torch.from_numpy(obs[a]).unsqueeze(0)).argmax(dim=-1).item())
                act_idx[a] = ai
                one_hot = np.zeros(spec.action_dims[a], dtype=np.float32)
                one_hot[ai] = 1.0
                env_act[a] = one_hot

            res = env.step(env_act)
            buf.add(obs, gs, act_idx, res.team_reward, res.obs, res.global_state, res.terminated)
            if res.done:
                ep_seed += 1
                obs, gs = env.reset(seed=ep_seed)
            else:
                obs, gs = res.obs, res.global_state

            if step_idx > learning_starts and step_idx % train_freq == 0 and buf.size >= batch_size:
                b = buf.sample(batch_size)
                b_obs, b_next_obs, b_act = b["obs"], b["next_obs"], b["act"]
                b_gs, b_next_gs, b_rew, b_term = b["gs"], b["next_gs"], b["rew"], b["term"]

                chosen_qs = [
                    q_nets[a](b_obs[a]).gather(1, b_act[a].unsqueeze(1)).squeeze(1) for a in agents
                ]
                with torch.no_grad():
                    # Double-DQN target per agent
                    next_qs = []
                    for a in agents:
                        best_a = q_nets[a](b_next_obs[a]).argmax(dim=-1, keepdim=True)
                        nq = tgt_nets[a](b_next_obs[a]).gather(1, best_a).squeeze(1)
                        next_qs.append(nq)

                if algo == "qmix":
                    assert mixer is not None and tgt_mixer is not None
                    q_tot = mixer(torch.stack(chosen_qs, dim=-1), b_gs)
                    with torch.no_grad():
                        next_q_tot = tgt_mixer(torch.stack(next_qs, dim=-1), b_next_gs)
                        target = b_rew + gamma * (1.0 - b_term) * next_q_tot
                    loss = F.mse_loss(q_tot, target)
                elif algo == "vdn":
                    q_tot = torch.stack(chosen_qs, dim=-1).sum(dim=-1)
                    with torch.no_grad():
                        next_q_tot = torch.stack(next_qs, dim=-1).sum(dim=-1)
                        target = b_rew + gamma * (1.0 - b_term) * next_q_tot
                    loss = F.mse_loss(q_tot, target)
                else:  # iql
                    loss = sum(
                        F.mse_loss(chosen_qs[i], b_rew + gamma * (1.0 - b_term) * next_qs[i])
                        for i in range(len(agents))
                    ) / len(agents)

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 10.0)
                opt.step()

                for a in agents:
                    _soft_update(q_nets[a], tgt_nets[a], tau)
                if mixer is not None and tgt_mixer is not None:
                    _soft_update(mixer, tgt_mixer, tau)

            if step_idx % eval_every == 0 or step_idx == total_steps:
                mr, sr = eval_discrete(task_id, q_nets, eval_seeds)
                curve_pts.append((step_idx, mr, sr))
                sps = step_idx / max(time.perf_counter() - t0, 1e-6)
                print(
                    f"  [seed={seed}] step={step_idx}/{total_steps} ({sps:.0f} sps, eps={eps:.2f})  eval_return={mr:.3f} ± {sr:.3f}",
                    flush=True,
                )
    finally:
        env.close()

    return {a: q_nets[a].eval() for a in agents}, curve_pts


# ---------------------------------------------------------------------------
# On-policy trainer: Discrete MAPPO / IPPO
# ---------------------------------------------------------------------------


def train_discrete_ppo(
    *,
    algo: str,
    task_id: str,
    seed: int,
    total_steps: int,
    hidden_dim: int,
    lr: float,
    gamma: float,
    gae_lambda: float,
    clip_eps: float,
    ppo_epochs: int,
    entropy_coef: float,
    rollout_steps: int,
    eval_every: int,
    eval_episodes: int,
) -> tuple[dict[str, DiscreteMLP], list[tuple[int, float, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    spec = get_task(task_id)
    agents = list(spec.agents)
    is_mappo = algo == "mappo"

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

    env = make_env(task_id)
    eval_seeds = spec.public_seeds[:eval_episodes]
    curve_pts: list[tuple[int, float, float]] = []

    m0, s0 = eval_discrete(task_id, actors, eval_seeds)
    curve_pts.append((0, m0, s0))
    print(f"  [seed={seed}] step=0/{total_steps}  eval_return={m0:.3f} ± {s0:.3f}", flush=True)

    ep_seed = seed * 1000
    obs, gs = env.reset(seed=ep_seed)
    env_steps = 0
    next_eval = eval_every
    t0 = time.perf_counter()

    try:
        while env_steps < total_steps:
            T = min(rollout_steps, total_steps - env_steps)
            b_obs = {a: np.zeros((T, spec.obs_dims[a]), dtype=np.float32) for a in agents}
            b_act = {a: np.zeros((T,), dtype=np.int64) for a in agents}
            b_lp = {a: np.zeros((T,), dtype=np.float32) for a in agents}
            b_val = {a: np.zeros((T,), dtype=np.float32) for a in agents}
            b_gs = np.zeros((T, spec.global_state_dim), dtype=np.float32)
            b_rew = np.zeros((T,), dtype=np.float32)
            b_done = np.zeros((T,), dtype=np.float32)

            for t in range(T):
                b_gs[t] = gs
                env_act: dict[str, np.ndarray] = {}
                with torch.no_grad():
                    v_shared = float(critic(torch.from_numpy(gs).unsqueeze(0)).item()) if is_mappo and critic is not None else 0.0
                    for a in agents:
                        b_obs[a][t] = obs[a]
                        o_t = torch.from_numpy(obs[a]).unsqueeze(0)
                        dist = torch.distributions.Categorical(logits=actors[a](o_t))
                        act_t = dist.sample()
                        ai = int(act_t.item())
                        b_act[a][t] = ai
                        b_lp[a][t] = float(dist.log_prob(act_t).item())
                        b_val[a][t] = v_shared if is_mappo else float(critics[a](o_t).item())  # type: ignore[index]
                        oh = np.zeros(spec.action_dims[a], dtype=np.float32)
                        oh[ai] = 1.0
                        env_act[a] = oh

                res = env.step(env_act)
                b_rew[t] = res.team_reward
                b_done[t] = float(res.done)
                env_steps += 1
                if res.done:
                    ep_seed += 1
                    obs, gs = env.reset(seed=ep_seed)
                else:
                    obs, gs = res.obs, res.global_state

            with torch.no_grad():
                last_v_shared = float(critic(torch.from_numpy(gs).unsqueeze(0)).item()) if is_mappo and critic is not None else 0.0
                last_vals = {
                    a: (last_v_shared if is_mappo else float(critics[a](torch.from_numpy(obs[a]).unsqueeze(0)).item()))  # type: ignore[index]
                    for a in agents
                }

            adv_by_a: dict[str, torch.Tensor] = {}
            ret_by_a: dict[str, torch.Tensor] = {}
            for a in agents:
                adv = np.zeros(T, dtype=np.float32)
                gae = 0.0
                for t in reversed(range(T)):
                    non_done = 1.0 - b_done[t]
                    next_v = last_vals[a] if t == T - 1 else b_val[a][t + 1]
                    delta = b_rew[t] + gamma * non_done * next_v - b_val[a][t]
                    gae = delta + gamma * gae_lambda * non_done * gae
                    adv[t] = gae
                ret = adv + b_val[a]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                adv_by_a[a] = torch.from_numpy(adv)
                ret_by_a[a] = torch.from_numpy(ret)

            t_gs = torch.from_numpy(b_gs)
            mb_size = max(64, T // 4)
            for _ in range(ppo_epochs):
                perm = np.random.permutation(T)
                for start in range(0, T, mb_size):
                    mb = perm[start : start + mb_size]
                    if is_mappo and critic is not None and critic_opt is not None:
                        v_loss = F.mse_loss(critic(t_gs[mb]), ret_by_a[agents[0]][mb])
                        critic_opt.zero_grad()
                        v_loss.backward()
                        nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                        critic_opt.step()

                    for a in agents:
                        o_mb = torch.from_numpy(b_obs[a][mb])
                        a_mb = torch.from_numpy(b_act[a][mb])
                        old_lp_mb = torch.from_numpy(b_lp[a][mb])
                        adv_mb = adv_by_a[a][mb]

                        dist = torch.distributions.Categorical(logits=actors[a](o_mb))
                        new_lp = dist.log_prob(a_mb)
                        ratio = torch.exp((new_lp - old_lp_mb).clamp(-20.0, 20.0))
                        s1 = ratio * adv_mb
                        s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_mb
                        loss = -torch.min(s1, s2).mean() - entropy_coef * dist.entropy().mean()
                        actor_opts[a].zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(actors[a].parameters(), 10.0)
                        actor_opts[a].step()

                        if not is_mappo and critics is not None:
                            v_loss = F.mse_loss(critics[a](o_mb), ret_by_a[a][mb])
                            critic_opts[a].zero_grad()
                            v_loss.backward()
                            nn.utils.clip_grad_norm_(critics[a].parameters(), 10.0)
                            critic_opts[a].step()

            if env_steps >= next_eval or env_steps >= total_steps:
                mr, sr = eval_discrete(task_id, actors, eval_seeds)
                curve_pts.append((env_steps, mr, sr))
                sps = env_steps / max(time.perf_counter() - t0, 1e-6)
                print(
                    f"  [seed={seed}] step={env_steps}/{total_steps} ({sps:.0f} sps)  eval_return={mr:.3f} ± {sr:.3f}",
                    flush=True,
                )
                next_eval = env_steps + eval_every
    finally:
        env.close()

    return {a: actors[a].eval() for a in agents}, curve_pts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Discrete cooperative MARL trainer (QMIX, VDN, IQL, MAPPO, IPPO)")
    parser.add_argument("--algo", choices=["qmix", "vdn", "iql", "mappo", "ippo"], required=True)
    parser.add_argument("--task", default="lbf-8x8-2p-2f-coop")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--total-steps", type=int, default=150_000)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--buffer-size", type=int, default=50_000)
    parser.add_argument("--learning-starts", type=int, default=2_000)
    parser.add_argument("--train-freq", type=int, default=2)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--eps-decay-frac", type=float, default=0.6)
    parser.add_argument("--rollout-steps", type=int, default=1000)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.02)
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--tuning-mode", choices=["fixed_suite", "per_env"], default="fixed_suite")
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    policies_dir = args.out / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)

    is_off_policy = args.algo in ("qmix", "vdn", "iql")
    print(f"Training discrete {args.algo.upper()} on {args.task} | steps={args.total_steps:,} | seeds={seeds}", flush=True)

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
                batch_size=args.batch_size,
                buffer_size=args.buffer_size,
                learning_starts=args.learning_starts,
                train_freq=args.train_freq,
                eps_start=args.eps_start,
                eps_end=args.eps_end,
                eps_decay_frac=args.eps_decay_frac,
                eval_every=args.eval_every,
                eval_episodes=args.eval_episodes,
            )
        else:
            exportable, pts = train_discrete_ppo(
                algo=args.algo,
                task_id=args.task,
                seed=seed,
                total_steps=args.total_steps,
                hidden_dim=args.hidden_dim,
                lr=args.lr,
                gamma=args.gamma,
                gae_lambda=0.95,
                clip_eps=args.clip_eps,
                ppo_epochs=args.ppo_epochs,
                entropy_coef=args.entropy_coef,
                rollout_steps=args.rollout_steps,
                eval_every=args.eval_every,
                eval_episodes=args.eval_episodes,
            )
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
    method_name = args.name or f"{args.algo.upper()}-{steps_label}"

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
        "qmix": "Monotonic QMIX value mixing with per-agent Double-DQN.",
        "vdn": "Additive Value-Decomposition Network (VDN) with per-agent Double-DQN.",
        "iql": "Independent Double-DQN baseline.",
        "mappo": "Discrete Categorical MAPPO with centralized value critic.",
        "ippo": "Discrete Categorical Independent PPO baseline.",
    }
    hp = {"lr": args.lr, "hidden_dim": args.hidden_dim, "gamma": args.gamma}
    if is_off_policy:
        hp.update({"batch_size": args.batch_size, "buffer_size": args.buffer_size, "tau": args.tau, "train_freq": args.train_freq})
    else:
        hp.update({"rollout_steps": args.rollout_steps, "ppo_epochs": args.ppo_epochs, "clip_eps": args.clip_eps, "entropy_coef": args.entropy_coef})

    meta = {
        "method_name": method_name,
        "info_class": info_class,
        "parameter_sharing": False,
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
