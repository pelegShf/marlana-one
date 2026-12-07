"""Command-line interface for MARL Arena (local MVP)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table

from marl_arena.curves import TrainingCurve, load_training_curve
from marl_arena.evaluator import EvalResult, evaluate_policy
from marl_arena.policy import DEFAULT_MAX_STEP_MS, PolicyValidationError
from marl_arena.publisher import publish_leaderboard
from marl_arena.scaffold import scaffold_starter_project
from marl_arena.store import LocalRunStore, generate_run_id, load_meta
from marl_arena.tasks import TASKS, get_task
from marl_arena.video import record_rollout_video, select_representative_seed

app = typer.Typer(
    name="marl-arena",
    help="Local-first MARL benchmark evaluator, ONNX validator, and static leaderboard.",
    no_args_is_help=True,
)
console = Console()


def _print_eval_summary(result: EvalResult) -> None:
    s = result.summary
    table = Table(title=f"Evaluation Summary — {result.task_id}")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="bold")

    table.add_row("IQM (95% CI)", f"{s.iqm:.2f}  [{s.iqm_ci_low:.2f}, {s.iqm_ci_high:.2f}]")
    table.add_row("Mean (95% CI)", f"{s.mean:.2f}  [{s.mean_ci_low:.2f}, {s.mean_ci_high:.2f}]")
    table.add_row("Median (95% CI)", f"{s.median:.2f}  [{s.median_ci_low:.2f}, {s.median_ci_high:.2f}]")
    table.add_row("Std / Min / Max", f"{s.std:.2f} / {s.min_return:.2f} / {s.max_return:.2f}")
    table.add_row("Copies × Episodes", f"{s.num_copies} × {s.episodes_per_copy} ({s.total_episodes} total)")
    max_p95 = max(c.bench_p95_ms for c in result.copies)
    table.add_row("Latency (p95 max)", f"{max_p95:.3f} ms / agent step")
    table.add_row("Wall Time", f"{result.wall_time_seconds:.2f} s")
    table.add_row("Env Spec", result.env_spec_version)
    console.print(table)


def _run_with_progress(
    policy_path: Path,
    task: str,
    *,
    use_public_seeds: bool,
    episodes: int | None,
    max_steps: int | None,
    max_step_ms: float,
    expected_copies: int | None = None,
) -> EvalResult:
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        ptask = progress.add_task(f"Evaluating {task}...", total=None)

        def _on_progress(done: int, total: int) -> None:
            progress.update(ptask, completed=done, total=total)

        return evaluate_policy(
            policy_path=policy_path,
            task_id=task,
            use_public_seeds=use_public_seeds,
            num_episodes=episodes,
            max_episode_steps=max_steps,
            max_step_ms=max_step_ms,
            expected_copies=expected_copies,
            progress_callback=_on_progress,
        )


def _resolve_curve(policy_path: Path, curve_path: Path | None) -> TrainingCurve | None:
    if curve_path is not None:
        return load_training_curve(curve_path)
    if policy_path.is_dir():
        for name in ("training_curve.json", "training_curve.csv"):
            candidate = policy_path / name
            if candidate.is_file():
                return load_training_curve(candidate)
    return None


@app.command("init")
def init_starter(
    target_dir: Path = typer.Argument(..., help="Directory to create starter template in"),
    task: str = typer.Option(..., "--task", "-t", help="Registered task ID (e.g. halfcheetah-2x3)"),
    method: str = typer.Option("MyMethod", "--method", help="Method name for meta.yaml"),
    info_class: str = typer.Option("CTDE", "--info-class", help="IL or CTDE"),
) -> None:
    """Scaffold a ready-to-run starter project (train.py + meta.yaml) for a task."""
    try:
        out = scaffold_starter_project(
            target_dir, task, method_name=method, info_class=info_class
        )
    except (KeyError, ValueError) as exc:
        console.print(f"[bold red]INIT FAILED:[/bold red] {exc}")
        raise typer.Exit(code=1)

    console.print(f"[bold green]Created starter kit for {task}[/bold green] in [cyan]{out}[/cyan]")
    console.print("Next steps:")
    console.print(f"  1. [cyan]uv run python {out}/train.py[/cyan]")
    console.print(f"  2. [cyan]uv run marl-arena check {out}/policies --task {task}[/cyan]")
    console.print(f"  3. [cyan]uv run marl-arena record {out}/policies --task {task} --meta {out}/meta.yaml[/cyan]")


@app.command("tasks")
def list_tasks() -> None:
    """List all registered tasks and their tensor dimensions."""
    table = Table(title="Registered MARL Arena Tasks")
    table.add_column("Task ID", style="cyan", no_wrap=True)
    table.add_column("Family")
    table.add_column("Description")
    table.add_column("Agents", justify="right")
    table.add_column("Obs Dims")
    table.add_column("Action Dims")
    table.add_column("Global State", justify="right")

    for spec in TASKS.values():
        table.add_row(
            spec.task_id,
            spec.family,
            spec.description,
            str(len(spec.agents)),
            str([spec.obs_dims[a] for a in spec.agents]),
            str([spec.action_dims[a] for a in spec.agents]),
            str(spec.global_state_dim),
        )
    console.print(table)


@app.command("check")
def check_policy(
    policy_path: Path = typer.Argument(..., help="Path to ONNX file or policy directory"),
    task: str = typer.Option(..., "--task", "-t", help="Registered task ID (e.g. halfcheetah-2x3)"),
    episodes: int = typer.Option(2, "--episodes", "-e", help="Public-seed episodes per copy"),
    max_steps: int = typer.Option(200, "--max-steps", help="Max steps per episode for quick check"),
    max_step_ms: float = typer.Option(DEFAULT_MAX_STEP_MS, "--max-step-ms", help="Per-agent step latency limit (ms)"),
) -> None:
    """Validate ONNX policy format, latency, and NaN safety on public seeds."""
    try:
        result = _run_with_progress(
            policy_path,
            task,
            use_public_seeds=True,
            episodes=episodes,
            max_steps=max_steps,
            max_step_ms=max_step_ms,
        )
    except (PolicyValidationError, KeyError, ValueError) as exc:
        console.print(f"[bold red]CHECK FAILED:[/bold red] {exc}")
        raise typer.Exit(code=1)

    console.print("[bold green]CHECK PASSED[/bold green]")
    _print_eval_summary(result)


@app.command("eval")
def eval_policy(
    policy_path: Path = typer.Argument(..., help="Path to ONNX file or policy directory"),
    task: str = typer.Option(..., "--task", "-t", help="Registered task ID"),
    episodes: Optional[int] = typer.Option(None, "--episodes", "-e", help="Episodes per copy (default: 32)"),
    fast: bool = typer.Option(False, "--fast", help="Quick local run (4 episodes, 250 steps)"),
    max_steps: Optional[int] = typer.Option(None, "--max-steps", help="Override max episode steps"),
    max_step_ms: float = typer.Option(DEFAULT_MAX_STEP_MS, "--max-step-ms", help="Per-agent latency limit (ms)"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Write full evaluation JSON to file"),
) -> None:
    """Evaluate a policy submission on evaluation seeds and print IQM + 95% CIs."""
    ep_count = 4 if fast and episodes is None else episodes
    step_cap = 250 if fast and max_steps is None else max_steps
    try:
        result = _run_with_progress(
            policy_path,
            task,
            use_public_seeds=False,
            episodes=ep_count,
            max_steps=step_cap,
            max_step_ms=max_step_ms,
        )
    except (PolicyValidationError, KeyError, ValueError) as exc:
        console.print(f"[bold red]EVAL FAILED:[/bold red] {exc}")
        raise typer.Exit(code=1)

    _print_eval_summary(result)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        console.print(f"Wrote evaluation JSON to [cyan]{out}[/cyan]")


@app.command("record")
def record_submission(
    policy_path: Path = typer.Argument(..., help="Path to ONNX file or policy directory"),
    task: str = typer.Option(..., "--task", "-t", help="Registered task ID"),
    meta: Optional[Path] = typer.Option(None, "--meta", "-m", help="Optional path to meta.yaml"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Method name (used when --meta is omitted)"),
    curve: Optional[Path] = typer.Option(None, "--curve", "-c", help="Optional training_curve.json/.csv (auto-detected if in policy dir)"),
    store_dir: Path = typer.Option(Path("data/runs"), "--store-dir", help="Local run store directory"),
    episodes: Optional[int] = typer.Option(None, "--episodes", "-e", help="Episodes per copy (default: 32)"),
    fast: bool = typer.Option(False, "--fast", help="Quick local run (4 episodes, 250 steps)"),
    max_steps: Optional[int] = typer.Option(None, "--max-steps", help="Override max episode steps"),
    max_step_ms: float = typer.Option(DEFAULT_MAX_STEP_MS, "--max-step-ms", help="Per-agent latency limit (ms)"),
    render_video: bool = typer.Option(True, "--video/--no-video", help="Record a median-episode MP4 rollout video"),
    video_steps: int = typer.Option(300, "--video-steps", help="Max steps in the rendered rollout video"),
    auto_publish: bool = typer.Option(True, "--publish/--no-publish", help="Update web/leaderboard.json after recording"),
    leaderboard_out: Path = typer.Option(Path("web/leaderboard.json"), "--leaderboard-out", help="Output path for leaderboard.json"),
) -> None:
    """Evaluate a policy, record video + training curve, and update the static leaderboard."""
    ep_count = 4 if fast and episodes is None else episodes
    step_cap = 250 if fast and max_steps is None else max_steps
    try:
        spec = get_task(task)
        if meta is not None:
            submission_meta = load_meta(meta)
        elif name is not None:
            from marl_arena.store import SubmissionMeta
            submission_meta = SubmissionMeta(method_name=name)
        else:
            raise ValueError("Provide either --meta <meta.yaml> or --name <method_name>")
        training_curve = _resolve_curve(policy_path, curve)
        result = _run_with_progress(
            policy_path,
            task,
            use_public_seeds=False,
            episodes=ep_count,
            max_steps=step_cap,
            max_step_ms=max_step_ms,
        )
    except Exception as exc:
        console.print(f"[bold red]RECORD FAILED:[/bold red] {exc}")
        raise typer.Exit(code=1)

    run_id = generate_run_id(result.task_id)
    video_relpath: str | None = None
    if render_video and spec.supports_render:
        copy_idx, rep_seed = select_representative_seed(result)
        rel = Path("videos") / f"{run_id}.mp4"
        video_file = leaderboard_out.parent / rel
        console.print(f"Rendering rollout video (copy {copy_idx}, seed {rep_seed})...")
        rendered = record_rollout_video(
            policy_path=policy_path,
            task_id=task,
            seed=rep_seed,
            output_path=video_file,
            copy_index=copy_idx,
            max_steps=min(video_steps, result.max_episode_steps),
        )
        if rendered is not None:
            video_relpath = rel.as_posix()

    # Bundle ONNX checkpoint (+ meta.yaml / training_curve.json if present) for download/resume
    checkpoint_relpath: str | None = None
    try:
        import zipfile

        ckpt_rel = Path("checkpoints") / f"{run_id}.zip"
        ckpt_file = leaderboard_out.parent / ckpt_rel
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ckpt_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if policy_path.is_file():
                zf.write(policy_path, arcname=policy_path.name)
            else:
                for f in sorted(policy_path.rglob("*")):
                    if f.is_file():
                        zf.write(f, arcname=f.relative_to(policy_path).as_posix())
            if meta is not None and meta.is_file():
                zf.write(meta, arcname="meta.yaml")
        checkpoint_relpath = ckpt_rel.as_posix()
    except Exception:
        checkpoint_relpath = None

    store = LocalRunStore(store_dir)
    record = store.save(
        submission_meta,
        result,
        run_id=run_id,
        training_curve=training_curve,
        video_relpath=video_relpath,
        checkpoint_relpath=checkpoint_relpath,
    )
    _print_eval_summary(result)
    if training_curve is not None:
        console.print(
            f"Attached training curve: [cyan]{len(training_curve.points)} points[/cyan] "
            f"(AUC={training_curve.auc:.2f})"
        )
    if video_relpath is not None:
        console.print(f"Saved rollout video to [cyan]{leaderboard_out.parent / video_relpath}[/cyan]")
    console.print(f"Saved run [bold green]{record.run_id}[/bold green] to [cyan]{store_dir}[/cyan]")

    if auto_publish:
        publish_leaderboard(store_dir=store_dir, output_path=leaderboard_out)
        console.print(f"Published static leaderboard to [cyan]{leaderboard_out}[/cyan]")


@app.command("publish")
def publish_cmd(
    store_dir: Path = typer.Option(Path("data/runs"), "--store-dir", help="Local run store directory"),
    out: Path = typer.Option(Path("web/leaderboard.json"), "--out", "-o", help="Output path for leaderboard.json"),
) -> None:
    """Generate static leaderboard.json from all locally recorded runs."""
    payload = publish_leaderboard(store_dir=store_dir, output_path=out)
    total_entries = sum(len(v) for v in payload["leaderboard"].values())
    console.print(
        f"Published [bold green]{total_entries}[/bold green] leaderboard entries to [cyan]{out}[/cyan]"
    )
