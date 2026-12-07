"""Minimal Independent PPO (IPPO) trainer for any registered MARL Arena task.

Trains per-agent Gaussian actors + critics, logs a sample-efficiency curve with
`TrainingCurveLogger`, and exports self-contained ONNX policies (with observation
normalization baked into the ONNX graph) ready for `marl-arena record`.

Usage:
    uv run python examples/train_ippo.py --task halfcheetah-2x3 --total-steps 60000 --out policies_local/ippo_60k
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from marl_arena.curves import TrainingCurveLogger
from marl_arena.tasks import get_task, make_env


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


class AgentActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = torch.tanh(self.actor(obs))
        std = torch.exp(self.log_std.clamp(-3.0, 0.5))
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return action.clamp(-1.0, 1.0), log_prob, value

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = torch.tanh(self.actor(obs))
        std = torch.exp(self.log_std.clamp(-3.0, 0.5))
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return log_prob, entropy, value


class ExportableNormalizedActor(nn.Module):
    """Wraps a trained actor with frozen obs normalization for standalone ONNX export."""

    def __init__(self, actor: nn.Module, mean: np.ndarray, var: np.ndarray) -> None:
        super().__init__()
        self.actor = actor
        self.register_buffer("obs_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("obs_std", torch.tensor(np.sqrt(var + 1e-8), dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        norm_obs = torch.clamp((obs - self.obs_mean) / self.obs_std, -10.0, 10.0)
        return torch.tanh(self.actor(norm_obs))


def _eval_deterministic(
    task_id: str,
    models: dict[str, AgentActorCritic],
    norms: dict[str, RunningMeanStd],
    seeds: tuple[int, ...],
    max_steps: int = 250,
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
                    for a, model in models.items():
                        x = torch.from_numpy(norms[a].normalize(obs[a])).unsqueeze(0)
                        actions[a] = torch.tanh(model.actor(x)).squeeze(0).numpy()
                step = env.step(actions)
                ep_ret += step.team_reward
                obs = step.obs
                if step.done:
                    break
            returns.append(ep_ret)
    finally:
        env.close()
    return float(np.mean(returns)), float(np.std(returns))


def train_ippo(
    task_id: str,
    out_dir: Path,
    total_steps: int = 60_000,
    rollout_steps: int = 2048,
    eval_every: int = 10_000,
    seed: int = 0,
    lr: float = 3e-4,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    task = get_task(task_id)
    env = make_env(task_id)

    models = {
        a: AgentActorCritic(task.obs_dims[a], task.action_dims[a])
        for a in task.agents
    }
    optimizers = {
        a: torch.optim.Adam(models[a].parameters(), lr=lr, eps=1e-5)
        for a in task.agents
    }
    norms = {a: RunningMeanStd(task.obs_dims[a]) for a in task.agents}
    curve = TrainingCurveLogger(verified=False)

    # Initial step-0 evaluation
    eval_seeds = task.public_seeds[:4]
    mean0, std0 = _eval_deterministic(task_id, models, norms, eval_seeds)
    curve.log(0, mean0, std0)
    print(f"[step 0] eval_return={mean0:.1f} ± {std0:.1f}")

    obs, _ = env.reset(seed=seed)
    global_step = 0
    next_eval = eval_every
    ep_seed = seed + 1

    try:
        while global_step < total_steps:
            buf_obs = {a: np.zeros((rollout_steps, task.obs_dims[a]), dtype=np.float32) for a in task.agents}
            buf_act = {a: np.zeros((rollout_steps, task.action_dims[a]), dtype=np.float32) for a in task.agents}
            buf_logp = {a: np.zeros(rollout_steps, dtype=np.float32) for a in task.agents}
            buf_val = {a: np.zeros(rollout_steps, dtype=np.float32) for a in task.agents}
            buf_rew = np.zeros(rollout_steps, dtype=np.float32)
            buf_done = np.zeros(rollout_steps, dtype=np.float32)

            for t in range(rollout_steps):
                actions: dict[str, np.ndarray] = {}
                with torch.no_grad():
                    for a in task.agents:
                        norms[a].update(obs[a])
                        norm_o = norms[a].normalize(obs[a])
                        buf_obs[a][t] = norm_o
                        act_t, logp_t, val_t = models[a].act(torch.from_numpy(norm_o).unsqueeze(0))
                        act_np = act_t.squeeze(0).numpy()
                        buf_act[a][t] = act_np
                        buf_logp[a][t] = float(logp_t.item())
                        buf_val[a][t] = float(val_t.item())
                        actions[a] = act_np

                step = env.step(actions)
                buf_rew[t] = step.team_reward
                buf_done[t] = float(step.done)
                global_step += 1

                if step.done:
                    obs, _ = env.reset(seed=ep_seed)
                    ep_seed += 1
                else:
                    obs = step.obs

            # PPO update per agent (GAE + clipped surrogate)
            gamma, lam = 0.99, 0.95
            for a in task.agents:
                with torch.no_grad():
                    last_val = float(
                        models[a].critic(torch.from_numpy(norms[a].normalize(obs[a])).unsqueeze(0)).item()
                    )
                adv = np.zeros(rollout_steps, dtype=np.float32)
                last_gae = 0.0
                for t in reversed(range(rollout_steps)):
                    next_nonterm = 1.0 - buf_done[t]
                    next_val = last_val if t == rollout_steps - 1 else buf_val[a][t + 1]
                    delta = buf_rew[t] + gamma * next_val * next_nonterm - buf_val[a][t]
                    last_gae = delta + gamma * lam * next_nonterm * last_gae
                    adv[t] = last_gae
                ret = adv + buf_val[a]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                obs_t = torch.from_numpy(buf_obs[a])
                act_t = torch.from_numpy(buf_act[a])
                old_logp_t = torch.from_numpy(buf_logp[a])
                adv_t = torch.from_numpy(adv)
                ret_t = torch.from_numpy(ret)

                batch_size = 256
                for _ in range(5):
                    perm = torch.randperm(rollout_steps)
                    for start in range(0, rollout_steps, batch_size):
                        idx = perm[start : start + batch_size]
                        logp, ent, val = models[a].evaluate(obs_t[idx], act_t[idx])
                        ratio = torch.exp(logp - old_logp_t[idx])
                        surr1 = ratio * adv_t[idx]
                        surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_t[idx]
                        policy_loss = -torch.min(surr1, surr2).mean()
                        value_loss = 0.5 * ((val - ret_t[idx]) ** 2).mean()
                        loss = policy_loss + 0.5 * value_loss - 0.005 * ent.mean()

                        optimizers[a].zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(models[a].parameters(), 0.5)
                        optimizers[a].step()

            if global_step >= next_eval or global_step >= total_steps:
                mean_r, std_r = _eval_deterministic(task_id, models, norms, eval_seeds)
                curve.log(global_step, mean_r, std_r)
                print(f"[step {global_step}] eval_return={mean_r:.1f} ± {std_r:.1f}")
                next_eval += eval_every
    finally:
        env.close()

    # Export ONNX policies + meta.yaml + training_curve.json
    copy_dir = out_dir / "copy_0"
    copy_dir.mkdir(parents=True, exist_ok=True)
    for a in task.agents:
        export_model = ExportableNormalizedActor(
            models[a].actor, norms[a].mean, norms[a].var
        ).eval()
        dummy_obs = torch.zeros(1, task.obs_dims[a], dtype=torch.float32)
        torch.onnx.export(
            export_model,
            (dummy_obs,),
            str(copy_dir / f"{a}.onnx"),
            input_names=["obs"],
            output_names=["action"],
            opset_version=17,
            dynamo=False,
        )

    curve.save(out_dir / "training_curve.json")
    meta = {
        "method_name": f"IPPO-{total_steps // 1000}k",
        "info_class": "IL",
        "parameter_sharing": False,
        "declared_training_steps": global_step,
        "code_link": "examples/train_ippo.py",
        "track": "track1",
        "notes": f"PyTorch IPPO trained for {global_step:,} env steps (seed={seed})",
    }
    (out_dir / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    print(f"Saved ONNX policy, meta.yaml, and training_curve.json to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a minimal IPPO baseline and export ONNX")
    parser.add_argument("--task", default="halfcheetah-2x3")
    parser.add_argument("--out", type=Path, default=Path("policies_local/ippo_60k"))
    parser.add_argument("--total-steps", type=int, default=60_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train_ippo(
        task_id=args.task,
        out_dir=args.out,
        total_steps=args.total_steps,
        eval_every=args.eval_every,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
