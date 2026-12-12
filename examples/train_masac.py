"""Off-Policy Multi-Agent Soft Actor-Critic (MASAC) trainer for MARLana One.

Implements centralized twin Q-critics Q1/Q2(global_state, joint_actions),
per-agent squashed-Gaussian actors with automatic entropy tuning (alpha),
a replay buffer, multi-seed ONNX export, and averaged sample-efficiency curves.

Usage:
    uv run python examples/train_masac.py --task halfcheetah-2x3 --total-steps 200000 --seeds 0,1,2 --out policies_local/hc2x3_masac
"""

from __future__ import annotations

import argparse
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


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, act_dim)
        self.log_std_head = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action in [-1, 1] for ONNX export & evaluation."""
        h = self.net(obs)
        return torch.tanh(self.mu_head(h))

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mu = self.mu_head(h)
        log_std = self.log_std_head(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        x_t = dist.rsample()
        y_t = torch.tanh(x_t)
        log_prob = dist.log_prob(x_t) - torch.log(1.0 - y_t.pow(2) + 1e-6)
        return y_t, log_prob.sum(dim=-1)


class TwinQCritic(nn.Module):
    def __init__(self, state_dim: int, joint_act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        in_dim = state_dim + joint_act_dim
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, joint_act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([state, joint_act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        agents: list[str],
        obs_dims: dict[str, int],
        act_dims: dict[str, int],
        state_dim: int,
    ) -> None:
        self.capacity = capacity
        self.agents = agents
        self.ptr = 0
        self.size = 0

        self.obs = {a: np.zeros((capacity, obs_dims[a]), dtype=np.float32) for a in agents}
        self.next_obs = {a: np.zeros((capacity, obs_dims[a]), dtype=np.float32) for a in agents}
        self.acts = {a: np.zeros((capacity, act_dims[a]), dtype=np.float32) for a in agents}
        self.state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)

    def add(
        self,
        obs: dict[str, np.ndarray],
        state: np.ndarray,
        acts: dict[str, np.ndarray],
        rew: float,
        next_obs: dict[str, np.ndarray],
        next_state: np.ndarray,
        terminated: bool,
    ) -> None:
        idx = self.ptr
        for a in self.agents:
            self.obs[a][idx] = obs[a]
            self.next_obs[a][idx] = next_obs[a]
            self.acts[a][idx] = acts[a]
        self.state[idx] = state
        self.next_state[idx] = next_state
        self.rew[idx] = rew
        self.term[idx] = float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, Any]:
        idxs = np.random.randint(0, self.size, size=batch_size)
        return {
            "obs": {a: torch.from_numpy(self.obs[a][idxs]) for a in self.agents},
            "next_obs": {a: torch.from_numpy(self.next_obs[a][idxs]) for a in self.agents},
            "acts": {a: torch.from_numpy(self.acts[a][idxs]) for a in self.agents},
            "state": torch.from_numpy(self.state[idxs]),
            "next_state": torch.from_numpy(self.next_state[idxs]),
            "rew": torch.from_numpy(self.rew[idxs]),
            "term": torch.from_numpy(self.term[idxs]),
        }


def eval_deterministic(
    task_id: str,
    actors: dict[str, SquashedGaussianActor],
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


def train_single_seed(
    *,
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
    eval_every: int,
    eval_episodes: int,
    eval_max_steps: int,
    independent: bool = False,
) -> tuple[dict[str, SquashedGaussianActor], list[tuple[int, float, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    spec = get_task(task_id)
    agents = list(spec.agents)
    joint_act_dim = sum(spec.action_dims.values())

    actors = {a: SquashedGaussianActor(spec.obs_dims[a], spec.action_dims[a], hidden_dim=hidden_dim) for a in agents}
    actor_opts = {a: torch.optim.Adam(actors[a].parameters(), lr=lr) for a in agents}

    if independent:
        critics = {a: TwinQCritic(spec.obs_dims[a], spec.action_dims[a], hidden_dim=hidden_dim) for a in agents}
        target_critics = {a: TwinQCritic(spec.obs_dims[a], spec.action_dims[a], hidden_dim=hidden_dim) for a in agents}
        for a in agents:
            target_critics[a].load_state_dict(critics[a].state_dict())
        critic_opts = {a: torch.optim.Adam(critics[a].parameters(), lr=lr) for a in agents}
        critic = target_critic = critic_opt = None
    else:
        critic = TwinQCritic(spec.global_state_dim, joint_act_dim, hidden_dim=hidden_dim)
        target_critic = TwinQCritic(spec.global_state_dim, joint_act_dim, hidden_dim=hidden_dim)
        target_critic.load_state_dict(critic.state_dict())
        critic_opt = torch.optim.Adam(critic.parameters(), lr=lr)
        critics = target_critics = critic_opts = None

    # Automatic entropy tuning per agent
    target_entropies = {a: -float(spec.action_dims[a]) for a in agents}
    log_alphas = {a: torch.zeros(1, requires_grad=True) for a in agents}
    alpha_opts = {a: torch.optim.Adam([log_alphas[a]], lr=lr) for a in agents}

    buf = ReplayBuffer(buffer_size, agents, spec.obs_dims, spec.action_dims, spec.global_state_dim)

    env = make_env(task_id)
    ep_seed = seed * 1000
    obs, state = env.reset(seed=ep_seed)

    eval_seeds = spec.public_seeds[:eval_episodes]
    curve_pts: list[tuple[int, float, float]] = []
    m0, s0 = eval_deterministic(task_id, actors, eval_seeds, max_steps=eval_max_steps)
    curve_pts.append((0, m0, s0))
    print(f"  [seed={seed}] step=0/{total_steps}  eval_return={m0:.1f} ± {s0:.1f}", flush=True)

    t0 = time.perf_counter()
    try:
        for step_idx in range(1, total_steps + 1):
            if step_idx <= learning_starts:
                actions = {
                    a: np.random.uniform(spec.action_low, spec.action_high, size=spec.action_dims[a]).astype(np.float32)
                    for a in agents
                }
            else:
                actions = {}
                with torch.no_grad():
                    for a in agents:
                        o = torch.from_numpy(obs[a]).unsqueeze(0)
                        act_t, _ = actors[a].sample(o)
                        actions[a] = act_t.squeeze(0).numpy().astype(np.float32)

            res = env.step(actions)
            buf.add(obs, state, actions, res.team_reward, res.obs, res.global_state, res.terminated)

            if res.done:
                ep_seed += 1
                obs, state = env.reset(seed=ep_seed)
            else:
                obs, state = res.obs, res.global_state

            # Off-policy gradient update
            if step_idx > learning_starts and step_idx % train_freq == 0 and buf.size >= batch_size:
                batch = buf.sample(batch_size)

                if independent:
                    for a in agents:
                        with torch.no_grad():
                            na, nlp = actors[a].sample(batch["next_obs"][a])
                            alpha = log_alphas[a].exp().detach()
                            tq1, tq2 = target_critics[a](batch["next_obs"][a], na)
                            min_tq = torch.min(tq1, tq2) - alpha * nlp
                            target_q = batch["rew"] + gamma * (1.0 - batch["term"]) * min_tq

                        q1, q2 = critics[a](batch["obs"][a], batch["acts"][a])
                        c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                        critic_opts[a].zero_grad()
                        c_loss.backward()
                        nn.utils.clip_grad_norm_(critics[a].parameters(), 10.0)
                        critic_opts[a].step()

                        for p in critics[a].parameters():
                            p.requires_grad_(False)
                        new_a, lp = actors[a].sample(batch["obs"][a])
                        qa1, qa2 = critics[a](batch["obs"][a], new_a)
                        alpha = log_alphas[a].exp().detach()
                        a_loss = (alpha * lp - torch.min(qa1, qa2)).mean()
                        actor_opts[a].zero_grad()
                        a_loss.backward()
                        nn.utils.clip_grad_norm_(actors[a].parameters(), 10.0)
                        actor_opts[a].step()

                        alpha_loss = -(log_alphas[a] * (lp.detach() + target_entropies[a])).mean()
                        alpha_opts[a].zero_grad()
                        alpha_loss.backward()
                        alpha_opts[a].step()

                        for p in critics[a].parameters():
                            p.requires_grad_(True)

                        with torch.no_grad():
                            for p, tp in zip(critics[a].parameters(), target_critics[a].parameters()):
                                tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
                else:
                    # Critic update
                    with torch.no_grad():
                        next_acts_list = []
                        next_ent_term = torch.zeros(batch_size)
                        for a in agents:
                            na, nlp = actors[a].sample(batch["next_obs"][a])
                            next_acts_list.append(na)
                            alpha = log_alphas[a].exp().detach()
                            next_ent_term = next_ent_term + alpha * nlp
                        next_joint_act = torch.cat(next_acts_list, dim=-1)
                        tq1, tq2 = target_critic(batch["next_state"], next_joint_act)
                        min_tq = torch.min(tq1, tq2) - next_ent_term / len(agents)
                        target_q = batch["rew"] + gamma * (1.0 - batch["term"]) * min_tq

                    joint_act = torch.cat([batch["acts"][a] for a in agents], dim=-1)
                    q1, q2 = critic(batch["state"], joint_act)
                    critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

                    critic_opt.zero_grad()
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                    critic_opt.step()

                    # Per-agent actor & alpha updates (freeze critic grads for speed)
                    for p in critic.parameters():
                        p.requires_grad_(False)

                    cur_acts_detached = {a: batch["acts"][a] for a in agents}
                    for a in agents:
                        new_a, lp = actors[a].sample(batch["obs"][a])
                        joint_for_a = torch.cat(
                            [new_a if other == a else cur_acts_detached[other] for other in agents],
                            dim=-1,
                        )
                        qa1, qa2 = critic(batch["state"], joint_for_a)
                        alpha = log_alphas[a].exp().detach()
                        actor_loss = (alpha * lp - torch.min(qa1, qa2)).mean()

                        actor_opts[a].zero_grad()
                        actor_loss.backward()
                        nn.utils.clip_grad_norm_(actors[a].parameters(), 10.0)
                        actor_opts[a].step()

                        alpha_loss = -(log_alphas[a] * (lp.detach() + target_entropies[a])).mean()
                        alpha_opts[a].zero_grad()
                        alpha_loss.backward()
                        alpha_opts[a].step()

                    for p in critic.parameters():
                        p.requires_grad_(True)

                    # Polyak soft target update
                    with torch.no_grad():
                        for p, tp in zip(critic.parameters(), target_critic.parameters()):
                            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

            if step_idx % eval_every == 0 or step_idx == total_steps:
                mr, sr = eval_deterministic(task_id, actors, eval_seeds, max_steps=eval_max_steps)
                curve_pts.append((step_idx, mr, sr))
                fps = step_idx / max(time.perf_counter() - t0, 1e-6)
                print(
                    f"  [seed={seed}] step={step_idx}/{total_steps} ({fps:.0f} sps)  eval_return={mr:.1f} ± {sr:.1f}",
                    flush=True,
                )
    finally:
        env.close()

    return {a: actors[a].eval() for a in agents}, curve_pts


def main() -> None:
    parser = argparse.ArgumentParser(description="Off-Policy MASAC trainer for MARLana One")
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
    parser.add_argument("--train-freq", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--eval-max-steps", type=int, default=1000)
    parser.add_argument("--tuning-mode", choices=["fixed_suite", "per_env"], default="fixed_suite")
    parser.add_argument("--independent", action="store_true", help="Train ISAC (DTDE) with per-agent local critics")
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    policies_dir = args.out / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)

    algo_tag = "ISAC" if args.independent else "MASAC"
    print(f"Training {algo_tag} on {args.task} | steps={args.total_steps:,} | seeds={seeds}", flush=True)

    all_curves: list[list[tuple[int, float, float]]] = []
    for copy_idx, seed in enumerate(seeds):
        actors, curve_pts = train_single_seed(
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
            eval_every=args.eval_every,
            eval_episodes=args.eval_episodes,
            eval_max_steps=args.eval_max_steps,
            independent=args.independent,
        )
        export_per_agent_onnx(actors, task_id=args.task, out_dir=policies_dir, copy_idx=copy_idx)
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
    method_name = args.name or f"{algo_tag}-{steps_label}"
    meta = {
        "method_name": method_name,
        "info_class": "DTDE" if args.independent else "CTDE",
        "model_based": False,
        "parameter_sharing": False,
        "declared_training_steps": int(args.total_steps),
        "privileged_obs": "none" if args.independent else "global_state",
        "privileged_reward": "centralized",
        "critic_type": "independent" if args.independent else "centralized_asym_ac",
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
            "learning_starts": args.learning_starts,
        },
        "code_link": "examples/train_masac.py",
        "track": "track1",
        "notes": (
            "Independent Soft Actor-Critic (DTDE) baseline with per-agent local critics."
            if args.independent
            else "Off-policy Multi-Agent Soft Actor-Critic baseline."
        ),
    }
    meta_path = args.out / "meta.yaml"
    meta_path.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    print(f"\nDone! Exported {len(seeds)} copies to {policies_dir}")
    print(f"Record: uv run marl-arena record {policies_dir} --task {args.task} --meta {meta_path}")


if __name__ == "__main__":
    main()
