"""Model-Based Multi-Agent Soft Actor-Critic (MB-MASAC / MBPO-CTDE) for MARLana One.

Implements a centralized probabilistic ensemble world model (trained on real
transitions to predict next global state, next local observations, and team
reward) paired with Dyna/MBPO short-horizon imagined rollouts and decentralized
per-agent SAC actors.

At execution time, ONLY the decentralized per-agent actors are exported to ONNX
(strict zero-communication CTDE — verified by `marl-arena check`).

Usage:
    uv run python examples/train_mbpo.py --task halfcheetah-2x3 --total-steps 100000 --seeds 0,1,2 --out policies_local/hc2x3_mb_masac
"""

from __future__ import annotations

import argparse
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
from train_masac import ReplayBuffer, SquashedGaussianActor, TwinQCritic, eval_deterministic


class ProbabilisticEnsembleWorldModel(nn.Module):
    """Ensemble of E Gaussian dynamics models predicting (delta_state, delta_obs_cat, reward)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        ensemble_size: int = 5,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.ensemble_size = ensemble_size
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.models = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, out_dim * 2),
                )
                for _ in range(ensemble_size)
            ]
        )
        self.max_logvar = nn.Parameter(torch.full((out_dim,), 0.5))
        self.min_logvar = nn.Parameter(torch.full((out_dim,), -10.0))
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.elite_idxs: list[int] = list(range(min(3, ensemble_size)))

    def set_normalizer(self, x: torch.Tensor) -> None:
        mean = x.mean(dim=0)
        std = x.std(dim=0).clamp(min=1e-3)
        self.in_mean.copy_(mean)
        self.in_std.copy_(std)

    def _forward_one(self, idx: int, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xn = (x - self.in_mean) / self.in_std
        raw = self.models[idx](xn)
        mean, logvar = raw.chunk(2, dim=-1)
        logvar = self.max_logvar - F.softplus(self.max_logvar - logvar)
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
        return mean, logvar

    def fit(
        self,
        x_all: np.ndarray,
        y_all: np.ndarray,
        optimizer: torch.optim.Optimizer,
        epochs: int = 12,
        batch_size: int = 256,
    ) -> float:
        n = x_all.shape[0]
        if n < 64:
            return 0.0
        perm = np.random.permutation(n)
        val_n = max(32, min(int(0.1 * n), 2000))
        val_idx, train_idx = perm[:val_n], perm[val_n:]

        x_tr = torch.from_numpy(x_all[train_idx])
        y_tr = torch.from_numpy(y_all[train_idx])
        x_val = torch.from_numpy(x_all[val_idx])
        y_val = torch.from_numpy(y_all[val_idx])

        self.set_normalizer(x_tr)
        tr_n = x_tr.shape[0]

        for _ in range(epochs):
            order = torch.randperm(tr_n)
            for start in range(0, tr_n, batch_size):
                idx = order[start : start + batch_size]
                xb, yb = x_tr[idx], y_tr[idx]
                loss = torch.tensor(0.0)
                for m in range(self.ensemble_size):
                    mean, logvar = self._forward_one(m, xb)
                    inv_var = torch.exp(-logvar)
                    mse_loss = ((mean - yb).pow(2) * inv_var).mean()
                    var_loss = logvar.mean()
                    loss = loss + mse_loss + var_loss
                loss = loss + 0.01 * (self.max_logvar.sum() - self.min_logvar.sum())
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 10.0)
                optimizer.step()

        # Rank elites by validation MSE
        val_mses: list[tuple[float, int]] = []
        with torch.no_grad():
            for m in range(self.ensemble_size):
                mean, _ = self._forward_one(m, x_val)
                val_mses.append((float(F.mse_loss(mean, y_val).item()), m))
        val_mses.sort(key=lambda t: t[0])
        k_elite = max(1, min(3, self.ensemble_size))
        self.elite_idxs = [m for _, m in val_mses[:k_elite]]
        return float(np.mean([v for v, _ in val_mses[:k_elite]]))

    @torch.no_grad()
    def sample_step(self, x: torch.Tensor) -> torch.Tensor:
        idx = int(self.elite_idxs[np.random.randint(len(self.elite_idxs))])
        mean, logvar = self._forward_one(idx, x)
        std = torch.exp(0.5 * logvar)
        return mean + torch.randn_like(mean) * std


def _merge_batches(b1: dict[str, Any], b2: dict[str, Any], agents: list[str]) -> dict[str, Any]:
    return {
        "obs": {a: torch.cat([b1["obs"][a], b2["obs"][a]], dim=0) for a in agents},
        "next_obs": {a: torch.cat([b1["next_obs"][a], b2["next_obs"][a]], dim=0) for a in agents},
        "acts": {a: torch.cat([b1["acts"][a], b2["acts"][a]], dim=0) for a in agents},
        "state": torch.cat([b1["state"], b2["state"]], dim=0),
        "next_state": torch.cat([b1["next_state"], b2["next_state"]], dim=0),
        "rew": torch.cat([b1["rew"], b2["rew"]], dim=0),
        "term": torch.cat([b1["term"], b2["term"]], dim=0),
    }


def train_single_seed(
    *,
    task_id: str,
    seed: int,
    total_steps: int,
    hidden_dim: int,
    lr: float,
    model_lr: float,
    gamma: float,
    tau: float,
    batch_size: int,
    buffer_size: int,
    model_buffer_size: int,
    learning_starts: int,
    model_train_freq: int,
    model_epochs: int,
    rollout_batch: int,
    rollout_horizon: int,
    utd: int,
    real_ratio: float,
    ensemble_size: int,
    eval_every: int,
    eval_episodes: int,
    eval_max_steps: int,
) -> tuple[dict[str, SquashedGaussianActor], list[tuple[int, float, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    spec = get_task(task_id)
    agents = list(spec.agents)
    obs_dims = spec.obs_dims
    act_dims = spec.action_dims
    state_dim = spec.global_state_dim
    concat_obs_dim = sum(obs_dims[a] for a in agents)
    joint_act_dim = sum(act_dims[a] for a in agents)

    # Slices for unpacking concat_obs
    obs_slices: dict[str, slice] = {}
    off = 0
    for a in agents:
        obs_slices[a] = slice(off, off + obs_dims[a])
        off += obs_dims[a]

    actors = {a: SquashedGaussianActor(obs_dims[a], act_dims[a], hidden_dim=hidden_dim) for a in agents}
    actor_opts = {a: torch.optim.Adam(actors[a].parameters(), lr=lr) for a in agents}

    critic = TwinQCritic(state_dim, joint_act_dim, hidden_dim=hidden_dim)
    target_critic = TwinQCritic(state_dim, joint_act_dim, hidden_dim=hidden_dim)
    target_critic.load_state_dict(critic.state_dict())
    critic_opt = torch.optim.Adam(critic.parameters(), lr=lr)

    target_entropies = {a: -float(act_dims[a]) for a in agents}
    log_alphas = {a: torch.zeros(1, requires_grad=True) for a in agents}
    alpha_opts = {a: torch.optim.Adam([log_alphas[a]], lr=lr) for a in agents}

    wm_in_dim = state_dim + concat_obs_dim + joint_act_dim
    wm_out_dim = state_dim + concat_obs_dim + 1  # delta_state, delta_concat_obs, reward
    world_model = ProbabilisticEnsembleWorldModel(
        in_dim=wm_in_dim,
        out_dim=wm_out_dim,
        ensemble_size=ensemble_size,
        hidden_dim=hidden_dim,
    )
    wm_opt = torch.optim.Adam(world_model.parameters(), lr=model_lr, weight_decay=1e-5)

    real_buf = ReplayBuffer(buffer_size, agents, obs_dims, act_dims, state_dim)
    model_buf = ReplayBuffer(model_buffer_size, agents, obs_dims, act_dims, state_dim)

    env = make_env(task_id)
    ep_seed = seed * 1000
    obs, state = env.reset(seed=ep_seed)

    eval_seeds = spec.public_seeds[:eval_episodes]
    curve_pts: list[tuple[int, float, float]] = []
    m0, s0 = eval_deterministic(task_id, actors, eval_seeds, max_steps=eval_max_steps)
    curve_pts.append((0, m0, s0))
    print(f"  [seed={seed}] step=0/{total_steps}  eval_return={m0:.1f} ± {s0:.1f}", flush=True)

    t0 = time.perf_counter()
    last_wm_mse = 0.0
    try:
        for step_idx in range(1, total_steps + 1):
            if step_idx <= learning_starts:
                actions = {
                    a: np.random.uniform(spec.action_low, spec.action_high, size=act_dims[a]).astype(np.float32)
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
            real_buf.add(obs, state, actions, res.team_reward, res.obs, res.global_state, res.terminated)

            if res.done:
                ep_seed += 1
                obs, state = env.reset(seed=ep_seed)
            else:
                obs, state = res.obs, res.global_state

            # 1. Fit world model & generate imagined rollouts
            if step_idx >= learning_starts and step_idx % model_train_freq == 0:
                n_real = real_buf.size
                # Subsample up to 50k most recent transitions for fast CPU fitting
                max_fit = min(n_real, 50_000)
                idxs = np.random.choice(n_real, size=max_fit, replace=False) if n_real > max_fit else np.arange(n_real)
                s_arr = real_buf.state[idxs]
                ns_arr = real_buf.next_state[idxs]
                o_arr = np.concatenate([real_buf.obs[a][idxs] for a in agents], axis=-1)
                no_arr = np.concatenate([real_buf.next_obs[a][idxs] for a in agents], axis=-1)
                a_arr = np.concatenate([real_buf.acts[a][idxs] for a in agents], axis=-1)
                r_arr = real_buf.rew[idxs : idxs + 1] if False else real_buf.rew[idxs, None]

                x_all = np.concatenate([s_arr, o_arr, a_arr], axis=-1).astype(np.float32)
                y_all = np.concatenate([ns_arr - s_arr, no_arr - o_arr, r_arr], axis=-1).astype(np.float32)
                last_wm_mse = world_model.fit(x_all, y_all, wm_opt, epochs=model_epochs, batch_size=256)

                # Generate short-horizon imagined rollouts from real buffer states
                start_batch = real_buf.sample(rollout_batch)
                cur_state = start_batch["state"]
                cur_obs = {a: start_batch["obs"][a] for a in agents}
                with torch.no_grad():
                    for _ in range(rollout_horizon):
                        cur_acts: dict[str, torch.Tensor] = {}
                        for a in agents:
                            act_t, _ = actors[a].sample(cur_obs[a])
                            cur_acts[a] = act_t.clamp(spec.action_low, spec.action_high)
                        cur_obs_cat = torch.cat([cur_obs[a] for a in agents], dim=-1)
                        cur_act_cat = torch.cat([cur_acts[a] for a in agents], dim=-1)
                        wm_in = torch.cat([cur_state, cur_obs_cat, cur_act_cat], dim=-1)
                        pred = world_model.sample_step(wm_in)

                        d_state = pred[:, :state_dim]
                        d_obs_cat = pred[:, state_dim : state_dim + concat_obs_dim]
                        pred_rew = pred[:, -1]

                        next_state = (cur_state + d_state).clamp(-100.0, 100.0)
                        next_obs_cat = (cur_obs_cat + d_obs_cat).clamp(-100.0, 100.0)
                        next_obs = {a: next_obs_cat[:, obs_slices[a]] for a in agents}

                        # Vectorized write into model_buf
                        s_np = cur_state.numpy()
                        ns_np = next_state.numpy()
                        r_np = pred_rew.clamp(-50.0, 50.0).numpy()
                        o_np = {a: cur_obs[a].numpy() for a in agents}
                        no_np = {a: next_obs[a].numpy() for a in agents}
                        a_np = {a: cur_acts[a].numpy() for a in agents}
                        for b_i in range(rollout_batch):
                            model_buf.add(
                                {a: o_np[a][b_i] for a in agents},
                                s_np[b_i],
                                {a: a_np[a][b_i] for a in agents},
                                float(r_np[b_i]),
                                {a: no_np[a][b_i] for a in agents},
                                ns_np[b_i],
                                False,
                            )
                        cur_state = next_state
                        cur_obs = next_obs

            # 2. Dyna/MBPO SAC updates (mixing real + imagined transitions)
            if step_idx > learning_starts and real_buf.size >= batch_size:
                for _ in range(utd):
                    if model_buf.size >= batch_size:
                        n_real_b = max(1, int(batch_size * real_ratio))
                        n_mod_b = batch_size - n_real_b
                        batch = _merge_batches(real_buf.sample(n_real_b), model_buf.sample(n_mod_b), agents)
                    else:
                        batch = real_buf.sample(batch_size)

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

                    with torch.no_grad():
                        for p, tp in zip(critic.parameters(), target_critic.parameters()):
                            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

            if step_idx % eval_every == 0 or step_idx == total_steps:
                mr, sr = eval_deterministic(task_id, actors, eval_seeds, max_steps=eval_max_steps)
                curve_pts.append((step_idx, mr, sr))
                fps = step_idx / max(time.perf_counter() - t0, 1e-6)
                print(
                    f"  [seed={seed}] step={step_idx}/{total_steps} ({fps:.0f} sps, wm_mse={last_wm_mse:.4f})  "
                    f"eval_return={mr:.1f} ± {sr:.1f}",
                    flush=True,
                )
    finally:
        env.close()

    return {a: actors[a].eval() for a in agents}, curve_pts


def main() -> None:
    parser = argparse.ArgumentParser(description="Model-Based MASAC (MBPO-CTDE) trainer for MARLana One")
    parser.add_argument("--task", default="halfcheetah-2x3")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--total-steps", type=int, default=100_000)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--model-lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=200_000)
    parser.add_argument("--model-buffer-size", type=int, default=100_000)
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument("--model-train-freq", type=int, default=2_000)
    parser.add_argument("--model-epochs", type=int, default=10)
    parser.add_argument("--rollout-batch", type=int, default=400)
    parser.add_argument("--rollout-horizon", type=int, default=2)
    parser.add_argument("--utd", type=int, default=2)
    parser.add_argument("--real-ratio", type=float, default=0.2)
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=20_000)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--eval-max-steps", type=int, default=1000)
    parser.add_argument("--tuning-mode", choices=["fixed_suite", "per_env"], default="fixed_suite")
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    policies_dir = args.out / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training MB-MASAC on {args.task} | steps={args.total_steps:,} | seeds={seeds}", flush=True)

    all_curves: list[list[tuple[int, float, float]]] = []
    for copy_idx, seed in enumerate(seeds):
        actors, curve_pts = train_single_seed(
            task_id=args.task,
            seed=seed,
            total_steps=args.total_steps,
            hidden_dim=args.hidden_dim,
            lr=args.lr,
            model_lr=args.model_lr,
            gamma=args.gamma,
            tau=args.tau,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
            model_buffer_size=args.model_buffer_size,
            learning_starts=args.learning_starts,
            model_train_freq=args.model_train_freq,
            model_epochs=args.model_epochs,
            rollout_batch=args.rollout_batch,
            rollout_horizon=args.rollout_horizon,
            utd=args.utd,
            real_ratio=args.real_ratio,
            ensemble_size=args.ensemble_size,
            eval_every=args.eval_every,
            eval_episodes=args.eval_episodes,
            eval_max_steps=args.eval_max_steps,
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
    method_name = args.name or f"MB-MASAC-{steps_label}"
    meta = {
        "method_name": method_name,
        "info_class": "CTDE",
        "model_based": True,
        "parameter_sharing": False,
        "declared_training_steps": int(args.total_steps),
        "privileged_obs": "global_state",
        "privileged_reward": "centralized",
        "critic_type": "centralized_asym_ac",
        "communication": "none",
        "regime": "off_policy",
        "tuning_mode": args.tuning_mode,
        "hyperparams": {
            "lr": args.lr,
            "model_lr": args.model_lr,
            "hidden_dim": args.hidden_dim,
            "ensemble_size": args.ensemble_size,
            "rollout_horizon": args.rollout_horizon,
            "utd": args.utd,
            "real_ratio": args.real_ratio,
            "model_train_freq": args.model_train_freq,
            "batch_size": args.batch_size,
        },
        "code_link": "examples/train_mbpo.py",
        "track": "track1",
        "notes": "Model-based CTDE (MBPO-style probabilistic ensemble world model + decentralized SAC actors).",
    }
    meta_path = args.out / "meta.yaml"
    meta_path.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    print(f"\nDone! Exported {len(seeds)} copies to {policies_dir}")
    print(f"Record: uv run marl-arena record {policies_dir} --task {args.task} --meta {meta_path}")


if __name__ == "__main__":
    main()
