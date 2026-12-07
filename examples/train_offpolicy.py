"""Off-policy MATD3 & FACMAC trainer for MARLana One.

Implements two canonical continuous-action off-policy CTDE baselines:
  - MATD3  (Ackermann et al. / HARL): Twin delayed centralized critics + target policy smoothing
  - FACMAC (Peng et al., NeurIPS 2021): Per-agent Q_i(o_i, a_i) + QMIX monotonic mixing network
    with centralized factored policy gradients (fills the `value_mixing` protocol axis)

Usage:
    uv run python examples/train_offpolicy.py --algo matd3  --task halfcheetah-2x3 --total-steps 150000 --seeds 0,1,2 --out policies_local/hc2x3_matd3
    uv run python examples/train_offpolicy.py --algo facmac --task halfcheetah-2x3 --total-steps 150000 --seeds 0,1,2 --out policies_local/hc2x3_facmac
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from marl_arena.curves import TrainingCurveLogger
from marl_arena.export import export_per_agent_onnx
from marl_arena.tasks import get_task, make_env


# ---------------------------------------------------------------------------
# Replay Buffer
# ---------------------------------------------------------------------------


class MultiAgentReplayBuffer:
    def __init__(
        self,
        capacity: int,
        agents: list[str],
        obs_dims: dict[str, int],
        act_dims: dict[str, int],
        gs_dim: int,
    ) -> None:
        self.capacity = capacity
        self.agents = agents
        self.ptr = 0
        self.size = 0

        self.obs = {a: np.zeros((capacity, obs_dims[a]), dtype=np.float32) for a in agents}
        self.next_obs = {a: np.zeros((capacity, obs_dims[a]), dtype=np.float32) for a in agents}
        self.act = {a: np.zeros((capacity, act_dims[a]), dtype=np.float32) for a in agents}
        self.gs = np.zeros((capacity, gs_dim), dtype=np.float32)
        self.next_gs = np.zeros((capacity, gs_dim), dtype=np.float32)
        self.rew = np.zeros((capacity,), dtype=np.float32)
        self.term = np.zeros((capacity,), dtype=np.float32)

    def add(
        self,
        obs: dict[str, np.ndarray],
        gs: np.ndarray,
        act: dict[str, np.ndarray],
        rew: float,
        next_obs: dict[str, np.ndarray],
        next_gs: np.ndarray,
        terminated: bool,
    ) -> None:
        idx = self.ptr
        for a in self.agents:
            self.obs[a][idx] = obs[a]
            self.next_obs[a][idx] = next_obs[a]
            self.act[a][idx] = act[a]
        self.gs[idx] = gs
        self.next_gs[idx] = next_gs
        self.rew[idx] = rew
        self.term[idx] = float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, object]:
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


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------


class DetActor(nn.Module):
    """Deterministic continuous actor with tanh output in [-1, 1]."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


class TwinCentralizedCritic(nn.Module):
    """Twin Q-networks Q1(s, a_1..a_n), Q2(s, a_1..a_n) for MATD3."""

    def __init__(self, gs_dim: int, total_act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        in_dim = gs_dim + total_act_dim
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, gs: torch.Tensor, joint_act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([gs, joint_act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q1_only(self, gs: torch.Tensor, joint_act: torch.Tensor) -> torch.Tensor:
        return self.q1(torch.cat([gs, joint_act], dim=-1)).squeeze(-1)


class AgentQNet(nn.Module):
    """Per-agent utility network Q_i(o_i, a_i) for FACMAC."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1)).squeeze(-1)


class QMixNetwork(nn.Module):
    """Monotonic QMIX-style mixing network Q_tot(Q_1..Q_n; s) with non-negative hyperweights."""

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
        # agent_qs: [B, n_agents], state: [B, state_dim]
        bs = agent_qs.shape[0]
        w1 = torch.abs(self.hyper_w1(state)).view(bs, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(bs, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), w1) + b1)

        w2 = torch.abs(self.hyper_w2(state)).view(bs, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(bs, 1, 1)
        q_tot = torch.bmm(hidden, w2) + b2
        return q_tot.view(bs)


def _soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for sp, tp in zip(source.parameters(), target.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


# ---------------------------------------------------------------------------
# Deterministic evaluation
# ---------------------------------------------------------------------------


def eval_deterministic(
    task_id: str,
    actors: dict[str, DetActor],
    seeds: tuple[int, ...],
    max_steps: int,
) -> tuple[float, float]:
    env = make_env(task_id)
    returns: list[float] = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            ep_ret = 0.0
            for _ in range(max_steps):
                actions = {}
                with torch.no_grad():
                    for a, actor in actors.items():
                        o = torch.from_numpy(obs[a]).unsqueeze(0)
                        actions[a] = actor(o).squeeze(0).numpy().astype(np.float32)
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
    hidden_dim: int,
    lr: float,
    gamma: float,
    tau: float,
    batch_size: int,
    buffer_size: int,
    learning_starts: int,
    train_freq: int,
    policy_delay: int,
    expl_noise: float,
    target_noise: float,
    noise_clip: float,
    eval_every: int,
    eval_episodes: int,
    eval_max_steps: int,
) -> tuple[dict[str, DetActor], list[tuple[int, float, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    spec = get_task(task_id)
    agents = list(spec.agents)
    total_act_dim = sum(spec.action_dims[a] for a in agents)
    is_matd3 = algo == "matd3"

    actors = {a: DetActor(spec.obs_dims[a], spec.action_dims[a], hidden_dim=hidden_dim) for a in agents}
    target_actors = {a: copy.deepcopy(actors[a]) for a in agents}
    actor_params = [p for a in agents for p in actors[a].parameters()]
    actor_opt = torch.optim.Adam(actor_params, lr=lr)

    if is_matd3:
        critic = TwinCentralizedCritic(spec.global_state_dim, total_act_dim, hidden_dim=hidden_dim)
        target_critic = copy.deepcopy(critic)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=lr)
        agent_qs = None
        target_agent_qs = None
        mixer = None
        target_mixer = None
    else:
        critic = None
        target_critic = None
        agent_qs = {a: AgentQNet(spec.obs_dims[a], spec.action_dims[a], hidden_dim=128) for a in agents}
        target_agent_qs = {a: copy.deepcopy(agent_qs[a]) for a in agents}
        mixer = QMixNetwork(len(agents), spec.global_state_dim, embed_dim=32)
        target_mixer = copy.deepcopy(mixer)
        critic_params = [p for a in agents for p in agent_qs[a].parameters()] + list(mixer.parameters())
        critic_opt = torch.optim.Adam(critic_params, lr=lr)

    buf = MultiAgentReplayBuffer(
        capacity=buffer_size,
        agents=agents,
        obs_dims=spec.obs_dims,
        act_dims=spec.action_dims,
        gs_dim=spec.global_state_dim,
    )

    env = make_env(task_id)
    eval_seeds = spec.public_seeds[:eval_episodes]
    curve_pts: list[tuple[int, float, float]] = []

    m0, s0 = eval_deterministic(task_id, actors, eval_seeds, max_steps=eval_max_steps)
    curve_pts.append((0, m0, s0))
    print(f"  [seed={seed}] step=0/{total_steps}  eval_return={m0:.1f} ± {s0:.1f}", flush=True)

    ep_seed = seed * 1000
    obs, gs = env.reset(seed=ep_seed)
    t0 = time.perf_counter()
    grad_steps = 0

    try:
        for step_idx in range(1, total_steps + 1):
            actions: dict[str, np.ndarray] = {}
            if step_idx <= learning_starts:
                for a in agents:
                    actions[a] = np.random.uniform(
                        spec.action_low, spec.action_high, size=(spec.action_dims[a],)
                    ).astype(np.float32)
            else:
                with torch.no_grad():
                    for a in agents:
                        o_t = torch.from_numpy(obs[a]).unsqueeze(0)
                        mu = actors[a](o_t).squeeze(0).numpy()
                        noise = np.random.normal(0.0, expl_noise, size=mu.shape)
                        actions[a] = np.clip(mu + noise, spec.action_low, spec.action_high).astype(np.float32)

            res = env.step(actions)
            buf.add(obs, gs, actions, res.team_reward, res.obs, res.global_state, res.terminated)

            if res.done:
                ep_seed += 1
                obs, gs = env.reset(seed=ep_seed)
            else:
                obs, gs = res.obs, res.global_state

            if step_idx > learning_starts and step_idx % train_freq == 0 and buf.size >= batch_size:
                grad_steps += 1
                batch = buf.sample(batch_size)
                b_obs: dict[str, torch.Tensor] = batch["obs"]  # type: ignore[assignment]
                b_next_obs: dict[str, torch.Tensor] = batch["next_obs"]  # type: ignore[assignment]
                b_act: dict[str, torch.Tensor] = batch["act"]  # type: ignore[assignment]
                b_gs: torch.Tensor = batch["gs"]  # type: ignore[assignment]
                b_next_gs: torch.Tensor = batch["next_gs"]  # type: ignore[assignment]
                b_rew: torch.Tensor = batch["rew"]  # type: ignore[assignment]
                b_term: torch.Tensor = batch["term"]  # type: ignore[assignment]

                # Smoothed target actions
                with torch.no_grad():
                    next_acts: dict[str, torch.Tensor] = {}
                    for a in agents:
                        na = target_actors[a](b_next_obs[a])
                        noise = (torch.randn_like(na) * target_noise).clamp(-noise_clip, noise_clip)
                        next_acts[a] = (na + noise).clamp(spec.action_low, spec.action_high)

                    if is_matd3:
                        assert target_critic is not None
                        next_joint = torch.cat([next_acts[a] for a in agents], dim=-1)
                        tq1, tq2 = target_critic(b_next_gs, next_joint)
                        target_q = b_rew + gamma * (1.0 - b_term) * torch.min(tq1, tq2)
                    else:
                        assert target_agent_qs is not None and target_mixer is not None
                        t_qs = torch.stack([target_agent_qs[a](b_next_obs[a], next_acts[a]) for a in agents], dim=-1)
                        tq_tot = target_mixer(t_qs, b_next_gs)
                        target_q = b_rew + gamma * (1.0 - b_term) * tq_tot

                # Critic update
                if is_matd3:
                    assert critic is not None
                    joint_act = torch.cat([b_act[a] for a in agents], dim=-1)
                    q1, q2 = critic(b_gs, joint_act)
                    critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                    critic_opt.zero_grad()
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                    critic_opt.step()
                else:
                    assert agent_qs is not None and mixer is not None
                    cur_qs = torch.stack([agent_qs[a](b_obs[a], b_act[a]) for a in agents], dim=-1)
                    q_tot = mixer(cur_qs, b_gs)
                    critic_loss = F.mse_loss(q_tot, target_q)
                    critic_opt.zero_grad()
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(
                        [p for a in agents for p in agent_qs[a].parameters()] + list(mixer.parameters()), 10.0
                    )
                    critic_opt.step()

                # Delayed actor update + Polyak target sync
                if grad_steps % policy_delay == 0:
                    pred_acts = {a: actors[a](b_obs[a]) for a in agents}
                    if is_matd3:
                        assert critic is not None
                        for p in critic.parameters():
                            p.requires_grad_(False)
                        pred_joint = torch.cat([pred_acts[a] for a in agents], dim=-1)
                        actor_loss = -critic.q1_only(b_gs, pred_joint).mean()
                        actor_opt.zero_grad()
                        actor_loss.backward()
                        nn.utils.clip_grad_norm_(actor_params, 10.0)
                        actor_opt.step()
                        for p in critic.parameters():
                            p.requires_grad_(True)
                    else:
                        assert agent_qs is not None and mixer is not None
                        for a in agents:
                            for p in agent_qs[a].parameters():
                                p.requires_grad_(False)
                        for p in mixer.parameters():
                            p.requires_grad_(False)
                        pred_qs = torch.stack([agent_qs[a](b_obs[a], pred_acts[a]) for a in agents], dim=-1)
                        actor_loss = -mixer(pred_qs, b_gs).mean()
                        actor_opt.zero_grad()
                        actor_loss.backward()
                        nn.utils.clip_grad_norm_(actor_params, 10.0)
                        actor_opt.step()
                        for a in agents:
                            for p in agent_qs[a].parameters():
                                p.requires_grad_(True)
                        for p in mixer.parameters():
                            p.requires_grad_(True)

                    for a in agents:
                        _soft_update(actors[a], target_actors[a], tau)
                    if is_matd3:
                        assert critic is not None and target_critic is not None
                        _soft_update(critic, target_critic, tau)
                    else:
                        assert agent_qs is not None and target_agent_qs is not None
                        assert mixer is not None and target_mixer is not None
                        for a in agents:
                            _soft_update(agent_qs[a], target_agent_qs[a], tau)
                        _soft_update(mixer, target_mixer, tau)

            if step_idx % eval_every == 0 or step_idx == total_steps:
                mean_r, std_r = eval_deterministic(task_id, actors, eval_seeds, max_steps=eval_max_steps)
                curve_pts.append((step_idx, mean_r, std_r))
                elapsed = time.perf_counter() - t0
                sps = step_idx / max(elapsed, 1e-6)
                print(
                    f"  [seed={seed}] step={step_idx}/{total_steps} ({sps:.0f} sps)  eval_return={mean_r:.1f} ± {std_r:.1f}",
                    flush=True,
                )
    finally:
        env.close()

    return {a: actors[a].eval() for a in agents}, curve_pts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Off-policy MATD3 & FACMAC trainer for MARLana One")
    parser.add_argument("--algo", choices=["matd3", "facmac"], required=True)
    parser.add_argument("--task", default="halfcheetah-2x3")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--total-steps", type=int, default=150_000)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=200_000)
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument("--train-freq", type=int, default=2)
    parser.add_argument("--policy-delay", type=int, default=2)
    parser.add_argument("--expl-noise", type=float, default=0.1)
    parser.add_argument("--target-noise", type=float, default=0.2)
    parser.add_argument("--noise-clip", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=15_000)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--eval-max-steps", type=int, default=1000)
    parser.add_argument("--tuning-mode", choices=["fixed_suite", "per_env"], default="fixed_suite")
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    policies_dir = args.out / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training {args.algo.upper()} on {args.task} | steps={args.total_steps:,} | seeds={seeds}", flush=True)

    all_curves: list[list[tuple[int, float, float]]] = []
    for copy_idx, seed in enumerate(seeds):
        exportable, curve_pts = train_single_seed(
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
            policy_delay=args.policy_delay,
            expl_noise=args.expl_noise,
            target_noise=args.target_noise,
            noise_clip=args.noise_clip,
            eval_every=args.eval_every,
            eval_episodes=args.eval_episodes,
            eval_max_steps=args.eval_max_steps,
        )
        export_per_agent_onnx(exportable, task_id=args.task, out_dir=policies_dir, copy_idx=copy_idx)
        all_curves.append(curve_pts)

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
    method_name = args.name or f"{args.algo.upper()}-{steps_label}"
    is_matd3 = args.algo == "matd3"
    meta = {
        "method_name": method_name,
        "info_class": "CTDE",
        "parameter_sharing": False,
        "declared_training_steps": int(args.total_steps),
        "privileged_obs": "global_state",
        "privileged_reward": "centralized",
        "critic_type": "centralized_asym_ac" if is_matd3 else "value_mixing",
        "communication": "none",
        "regime": "off_policy",
        "tuning_mode": args.tuning_mode,
        "hyperparams": {
            "lr": args.lr,
            "hidden_dim": args.hidden_dim,
            "batch_size": args.batch_size,
            "buffer_size": args.buffer_size,
            "tau": args.tau,
            "gamma": args.gamma,
            "train_freq": args.train_freq,
            "policy_delay": args.policy_delay,
            "expl_noise": args.expl_noise,
        },
        "code_link": "examples/train_offpolicy.py",
        "track": "track1",
        "notes": (
            "Twin delayed centralized-critic deterministic policy gradient (MATD3)."
            if is_matd3
            else "Factored multi-agent policy gradient with monotonic QMIX value mixing (FACMAC)."
        ),
    }
    meta_path = args.out / "meta.yaml"
    meta_path.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    print(f"\nDone! Exported {len(seeds)} copies to {policies_dir}")
    print(f"Validate: uv run marl-arena check {policies_dir} --task {args.task}")
    print(f"Record:   uv run marl-arena record {policies_dir} --task {args.task} --meta {meta_path}")


if __name__ == "__main__":
    main()
