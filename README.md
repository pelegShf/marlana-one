# MARL Arena (Local MVP)

Local-first Track 1 evaluator, ONNX policy validator, rollout video recorder, sample-efficiency curve plotter, and static leaderboard.

## Quickstart

```bash
# 1. Install dependencies
uv sync

# 2. List registered tasks
uv run marl-arena tasks

# 3. Train a minimal PyTorch IPPO baseline (exports ONNX + meta.yaml + training_curve.json)
uv run python examples/train_ippo.py --task halfcheetah-2x3 --total-steps 60000 --out policies_local/ippo_60k

# 4. Validate on public seeds (same code path as evaluation)
uv run marl-arena check policies_local/ippo_60k --task halfcheetah-2x3

# 5. Evaluate, render a median-episode MP4 rollout, attach training_curve.json, and publish
uv run marl-arena record policies_local/ippo_60k --task halfcheetah-2x3 --meta policies_local/ippo_60k/meta.yaml --fast

# 6. View the local static leaderboard (curves + rollout video player)
python3 -m http.server -d web 8000
# Open http://localhost:8000
```

## Adding a New or Custom Environment

Any environment that implements the 4-method `ArenaEnv` protocol (`reset(seed)`, `step(actions)`, `render()`, `close()`) can be plugged into MARL Arena with `register_task()` in `src/marl_arena/tasks.py`:

```python
from marl_arena.tasks import TaskSpec, register_task

register_task(
    TaskSpec(
        task_id="my-custom-env",
        family="custom",
        description="My custom 2-agent cooperative task",
        max_episode_steps=200,
        agents=("agent_0", "agent_1"),
        obs_dims={"agent_0": 10, "agent_1": 10},
        action_dims={"agent_0": 2, "agent_1": 2},
        global_state_dim=20,
        factory=lambda spec, render: MyCustomEnv(spec, render=render),
        version_fn=lambda: "my-custom-env==0.1.0",
        supports_render=True,
    )
)
```

Once registered, the task automatically works with `marl-arena tasks`, `check`, `eval`, `record` (including rollout video capture), `publish`, and the static leaderboard UI (including automatic env-family tabs).

## Logging Sample-Efficiency Curves

Drop `TrainingCurveLogger` into any training script:

```python
from marl_arena.curves import TrainingCurveLogger

curve = TrainingCurveLogger()
curve.log(step=0, return_mean=-2.0, return_std=0.5)
curve.log(step=50_000, return_mean=320.0, return_std=25.0)
curve.save(out_dir / "training_curve.json")
```

`marl-arena record` auto-detects `training_curve.json` (or `.csv`) inside the policy directory, computes the normalized Curve AUC, and plots it in `web/index.html`.
