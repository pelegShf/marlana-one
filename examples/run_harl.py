"""Official PKU-MARL HARL adapter for MARLana One.

Reuses the unmodified upstream `harl` runners, actors, critics, replay/rollout buffers,
and official YAML configs (`examples/harl_configs/<algo>.yaml`) on any MARLana One task,
then exports trained policies to ONNX + training_curve.json + meta.yaml for `marl-arena record`.

Supported upstream HARL algorithms:
  Off-policy: hasac, hatd3, haddpg, matd3
  On-policy:  happo, mappo

Usage:
    uv run python examples/run_harl.py --algo hasac --task halfcheetah-2x3 --total-steps 500000 --seeds 0,1,2 --out policies_local/hc2x3_harl_hasac
    uv run python examples/run_harl.py --algo happo --task halfcheetah-2x3 --total-steps 500000 --seeds 0,1,2 --out policies_local/hc2x3_harl_happo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import yaml

# NumPy 2.x compatibility shim for upstream PKU-MARL/HARL (uses legacy np.int / np.float / np.bool)
for _alias, _builtin in (("int", int), ("float", float), ("bool", bool)):
    if not hasattr(np, _alias):
        setattr(np, _alias, _builtin)

from marl_arena.curves import TrainingCurveLogger
from marl_arena.export import export_per_agent_onnx
from marl_arena.tasks import get_task, make_env


# ---------------------------------------------------------------------------
# Thin HARL-compatible environment wrapper around MARLana One's `make_env`
# ---------------------------------------------------------------------------


class MarlArenaHarlEnv:
    """Adapts any MARLana One BaseTaskEnv to HARL's expected multi-agent env interface."""

    def __init__(self, env_args: dict[str, Any]) -> None:
        self.task_id: str = env_args["task_id"]
        self._env = make_env(self.task_id)
        self.spec = self._env.spec
        self.agents = list(self.spec.agents)
        self.n_agents = len(self.agents)
        self._seed = int(env_args.get("seed", 0))
        self._ep_count = 0

        self.observation_space = [
            gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.spec.obs_dims[a],), dtype=np.float32
            )
            for a in self.agents
        ]
        self.share_observation_space = [
            gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.spec.global_state_dim,), dtype=np.float32
            )
            for _ in self.agents
        ]
        self.action_space = [
            gym.spaces.Box(
                low=float(self.spec.action_low),
                high=float(self.spec.action_high),
                shape=(self.spec.action_dims[a],),
                dtype=np.float32,
            )
            for a in self.agents
        ]

    def seed(self, seed: int) -> None:
        self._seed = int(seed)
        self._ep_count = 0

    def reset(self):
        obs_dict, gs = self._env.reset(seed=self._seed + self._ep_count)
        self._ep_count += 1
        obs_list = [np.asarray(obs_dict[a], dtype=np.float32) for a in self.agents]
        share_obs = [np.asarray(gs, dtype=np.float32) for _ in self.agents]
        return obs_list, share_obs, None

    def step(self, actions):
        act_dict = {}
        for idx, a in enumerate(self.agents):
            arr = np.asarray(actions[idx], dtype=np.float32).reshape(self.spec.action_dims[a])
            act_dict[a] = np.clip(arr, self.spec.action_low, self.spec.action_high)
        res = self._env.step(act_dict)

        obs_list = [np.asarray(res.obs[a], dtype=np.float32) for a in self.agents]
        share_obs = [np.asarray(res.global_state, dtype=np.float32) for _ in self.agents]
        rewards = [[float(res.team_reward)] for _ in self.agents]
        dones = [bool(res.done) for _ in self.agents]
        base_info: dict[str, Any] = {}
        if res.truncated and not res.terminated:
            base_info["bad_transition"] = True
        infos = [dict(base_info) for _ in self.agents]
        return obs_list, share_obs, rewards, dones, infos, None

    def close(self) -> None:
        self._env.close()


# ---------------------------------------------------------------------------
# Deterministic ONNX export wrappers for upstream HARL policy modules
# ---------------------------------------------------------------------------


class _HarlSquashedExport(nn.Module):
    """Deterministic ONNX wrapper for HARL SquashedGaussianPolicy (HASAC)."""

    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.net = policy.net
        self.mu_layer = policy.mu_layer
        self.act_limit = float(policy.act_limit)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.act_limit * torch.tanh(self.mu_layer(self.net(obs)))


class _HarlStochasticExport(nn.Module):
    """Deterministic ONNX wrapper for HARL StochasticPolicy (HAPPO / MAPPO)."""

    def __init__(self, policy: nn.Module, low: float, high: float) -> None:
        super().__init__()
        self.base = policy.base
        self.fc_mean = policy.act.action_out.fc_mean
        self.low = float(low)
        self.high = float(high)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.fc_mean(self.base(obs)), self.low, self.high)


class _HarlDetExport(nn.Module):
    """Deterministic ONNX wrapper for HARL DeterministicPolicy (HATD3 / HADDPG / MATD3)."""

    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.policy(obs)


def _wrap_harl_actor_for_onnx(algo_actor: Any, action_low: float, action_high: float) -> nn.Module:
    policy = algo_actor.actor.cpu().eval()
    cls_name = policy.__class__.__name__
    if cls_name == "SquashedGaussianPolicy":
        return _HarlSquashedExport(policy).eval()
    if cls_name == "DeterministicPolicy":
        return _HarlDetExport(policy).eval()
    if cls_name == "StochasticPolicy":
        return _HarlStochasticExport(policy, action_low, action_high).eval()
    raise ValueError(f"Unsupported HARL policy class for ONNX export: {cls_name}")


# ---------------------------------------------------------------------------
# Register `marl_arena` into upstream HARL hooks (no HARL source edits)
# ---------------------------------------------------------------------------


def _register_harl_hooks() -> None:
    import harl.envs as harl_envs_pkg
    import harl.runners.off_policy_base_runner as off_base
    import harl.runners.on_policy_base_runner as on_base
    import harl.utils.configs_tools as cfg_tools
    import harl.utils.envs_tools as env_tools
    from harl.common.base_logger import BaseLogger
    from harl.envs.env_wrappers import ShareDummyVecEnv, ShareSubprocVecEnv

    class MarlArenaLogger(BaseLogger):
        def get_task_name(self):
            return self.env_args["task_id"]

    harl_envs_pkg.LOGGER_REGISTRY["marl_arena"] = MarlArenaLogger

    orig_make_train = env_tools.make_train_env
    orig_make_eval = env_tools.make_eval_env
    orig_get_num = env_tools.get_num_agents
    orig_get_task = cfg_tools.get_task_name

    def _make_vec(seed: int, n_threads: int, env_args: dict[str, Any]):
        def make_fn(rank: int):
            def _init():
                env = MarlArenaHarlEnv(env_args)
                env.seed(seed + rank * 1000)
                return env
            return _init

        if n_threads == 1:
            return ShareDummyVecEnv([make_fn(0)])
        return ShareSubprocVecEnv([make_fn(i) for i in range(n_threads)])

    def patched_make_train(env_name, seed, n_threads, env_args):
        if env_name == "marl_arena":
            return _make_vec(seed, n_threads, env_args)
        return orig_make_train(env_name, seed, n_threads, env_args)

    def patched_make_eval(env_name, seed, n_threads, env_args):
        if env_name == "marl_arena":
            return _make_vec(seed + 50_000, n_threads, env_args)
        return orig_make_eval(env_name, seed, n_threads, env_args)

    def patched_get_num(env, env_args, envs):
        if env == "marl_arena":
            return envs.n_agents
        return orig_get_num(env, env_args, envs)

    def patched_get_task(env, env_args):
        if env == "marl_arena":
            return env_args["task_id"]
        return orig_get_task(env, env_args)

    for mod in (env_tools, off_base, on_base):
        mod.make_train_env = patched_make_train
        mod.make_eval_env = patched_make_eval
        mod.get_num_agents = patched_get_num
    for mod in (cfg_tools, off_base, on_base):
        mod.get_task_name = patched_get_task
    on_base.LOGGER_REGISTRY["marl_arena"] = MarlArenaLogger


def _parse_progress_txt(path: Path) -> list[tuple[int, float]]:
    pts: list[tuple[int, float]] = []
    if not path.is_file():
        return pts
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split(",") if p.strip()]
        if len(parts) >= 2:
            try:
                pts.append((int(float(parts[0])), float(parts[1])))
            except ValueError:
                continue
    return pts


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official PKU-MARL HARL algorithms on MARLana One")
    parser.add_argument("--algo", choices=["hasac", "happo", "hatd3", "haddpg", "matd3", "mappo"], required=True)
    parser.add_argument("--task", default="halfcheetah-2x3")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--n-rollout-threads", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=5_000)
    parser.add_argument("--update-per-train", type=float, default=None)
    parser.add_argument("--config", type=Path, default=None, help="Optional HARL .yaml or tuned_configs .json path")
    parser.add_argument("--tuning-mode", choices=["fixed_suite", "per_env"], default="fixed_suite")
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    _register_harl_hooks()
    from harl.runners import RUNNER_REGISTRY

    cfg_path = args.config or (Path(__file__).parent / "harl_configs" / f"{args.algo}.yaml")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing official HARL config: {cfg_path}")

    spec = get_task(args.task)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    policies_dir = args.out / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)
    harl_logs = args.out / "harl_logs"

    is_off_policy = args.algo in ("hasac", "hatd3", "haddpg", "matd3")
    all_curves: list[list[tuple[int, float]]] = []
    final_algo_cfg: dict[str, Any] = {}

    for copy_idx, seed in enumerate(seeds):
        cfg_text = cfg_path.read_text(encoding="utf-8")
        raw_cfg = json.loads(cfg_text) if cfg_path.suffix == ".json" else yaml.safe_load(cfg_text)
        algo_args = raw_cfg["algo_args"] if isinstance(raw_cfg, dict) and "algo_args" in raw_cfg else raw_cfg
        algo_args["seed"]["seed_specify"] = True
        algo_args["seed"]["seed"] = int(seed)
        algo_args["device"]["cuda"] = torch.cuda.is_available()
        algo_args["logger"]["log_dir"] = str(harl_logs)
        algo_args["train"]["num_env_steps"] = int(args.total_steps)
        algo_args["eval"]["use_eval"] = True
        algo_args["eval"]["n_eval_rollout_threads"] = 1
        algo_args["eval"]["eval_episodes"] = int(args.eval_episodes)

        if is_off_policy:
            n_threads = args.n_rollout_threads or 4
            algo_args["train"]["n_rollout_threads"] = n_threads
            algo_args["train"]["warmup_steps"] = int(args.warmup_steps)
            # HARL off-policy eval_interval is counted in per-thread steps
            algo_args["train"]["eval_interval"] = max(1, int(args.eval_interval) // n_threads)
            if args.update_per_train is not None:
                algo_args["train"]["update_per_train"] = float(args.update_per_train)
        else:
            algo_args["train"]["n_rollout_threads"] = args.n_rollout_threads or 4
            algo_args["train"]["episode_length"] = min(500, spec.max_episode_steps)
            algo_args["train"]["eval_interval"] = max(
                1, args.eval_interval // (algo_args["train"]["n_rollout_threads"] * algo_args["train"]["episode_length"])
            )
            algo_args["model"]["use_recurrent_policy"] = False
            algo_args["model"]["use_naive_recurrent_policy"] = False

        final_algo_cfg = algo_args
        run_args = {"algo": args.algo, "env": "marl_arena", "exp_name": f"marlana_{args.task}"}
        env_args = {"task_id": args.task, "state_type": "EP"}

        print(f"\n=== Running official HARL {args.algo.upper()} on {args.task} | seed={seed} | steps={args.total_steps:,} ===", flush=True)
        runner = RUNNER_REGISTRY[args.algo](run_args, algo_args, env_args)
        runner.run()

        exportable = {
            agent_name: _wrap_harl_actor_for_onnx(
                runner.actor[idx], spec.action_low, spec.action_high
            )
            for idx, agent_name in enumerate(spec.agents)
        }
        export_per_agent_onnx(exportable, task_id=args.task, out_dir=policies_dir, copy_idx=copy_idx)

        progress_file = Path(runner.run_dir) / "progress.txt"
        all_curves.append(_parse_progress_txt(progress_file))
        runner.close()

    # Aggregate HARL evaluation curves across seeds
    non_empty = [c for c in all_curves if c]
    if non_empty:
        curve = TrainingCurveLogger()
        min_len = min(len(c) for c in non_empty)
        for i in range(min_len):
            step = non_empty[0][i][0]
            vals = [c[i][1] for c in non_empty]
            curve.log(step=step, return_mean=float(np.mean(vals)), return_std=float(np.std(vals)))
        curve.save(policies_dir / "training_curve.json")

    steps_label = f"{args.total_steps // 1_000_000}M" if args.total_steps >= 1_000_000 else f"{args.total_steps // 1_000}k"
    method_name = args.name or f"HARL-{args.algo.upper()}-{steps_label}"
    hp = {
        "source": "PKU-MARL/HARL",
        "algo": args.algo,
        "hidden_sizes": final_algo_cfg.get("model", {}).get("hidden_sizes"),
        "lr": final_algo_cfg.get("model", {}).get("lr"),
        "gamma": final_algo_cfg.get("algo", {}).get("gamma"),
        "n_rollout_threads": final_algo_cfg.get("train", {}).get("n_rollout_threads"),
    }
    if is_off_policy:
        hp["batch_size"] = final_algo_cfg.get("algo", {}).get("batch_size")
        hp["buffer_size"] = final_algo_cfg.get("algo", {}).get("buffer_size")
        hp["n_step"] = final_algo_cfg.get("algo", {}).get("n_step")
        hp["polyak"] = final_algo_cfg.get("algo", {}).get("polyak")
        hp["update_per_train"] = final_algo_cfg.get("train", {}).get("update_per_train")
        hp["auto_alpha"] = final_algo_cfg.get("algo", {}).get("auto_alpha")
        hp["alpha"] = final_algo_cfg.get("algo", {}).get("alpha")
        hp["use_valuenorm"] = final_algo_cfg.get("train", {}).get("use_valuenorm")
        hp["use_huber_loss"] = final_algo_cfg.get("algo", {}).get("use_huber_loss")
    else:
        hp["ppo_epoch"] = final_algo_cfg.get("algo", {}).get("ppo_epoch")
        hp["clip_param"] = final_algo_cfg.get("algo", {}).get("clip_param")

    meta = {
        "method_name": method_name,
        "info_class": "CTDE",
        "parameter_sharing": bool(final_algo_cfg.get("algo", {}).get("share_param", False)),
        "declared_training_steps": int(args.total_steps),
        "privileged_obs": "global_state",
        "privileged_reward": "centralized",
        "critic_type": "centralized_asym_ac",
        "communication": "none",
        "regime": "off_policy" if is_off_policy else "on_policy",
        "tuning_mode": args.tuning_mode,
        "hyperparams": {k: v for k, v in hp.items() if v is not None},
        "code_link": "https://github.com/PKU-MARL/HARL",
        "track": "track1",
        "notes": f"Official PKU-MARL HARL {args.algo.upper()} runner on MARLana One.",
    }
    meta_path = args.out / "meta.yaml"
    meta_path.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    print(f"\nDone! Exported {len(seeds)} copies to {policies_dir}")
    print(f"Validate: uv run marl-arena check {policies_dir} --task {args.task}")
    print(f"Record:   uv run marl-arena record {policies_dir} --task {args.task} --meta {meta_path}")


if __name__ == "__main__":
    main()
