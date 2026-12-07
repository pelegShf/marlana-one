"""One-line PyTorch -> ONNX export helpers guaranteed to match the MARL Arena contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from marl_arena.tasks import get_task


def export_per_agent_onnx(
    models: dict[str, Any],
    task_id: str,
    out_dir: Path | str,
    *,
    copy_idx: int = 0,
    hidden_shapes: dict[str, tuple[int, ...]] | None = None,
    opset_version: int = 17,
) -> Path:
    """Export one PyTorch nn.Module per agent into `<out_dir>/copy_<copy_idx>/<agent>.onnx`."""
    import torch

    task = get_task(task_id)
    copy_dir = Path(out_dir) / f"copy_{copy_idx}"
    copy_dir.mkdir(parents=True, exist_ok=True)

    missing = [a for a in task.agents if a not in models]
    if missing:
        raise ValueError(f"Missing models for agents {missing} on task '{task_id}'")

    for agent in task.agents:
        model = models[agent].eval()
        dummy_obs = torch.zeros(1, task.obs_dims[agent], dtype=torch.float32)

        if hidden_shapes and agent in hidden_shapes:
            dummy_h = torch.zeros(*hidden_shapes[agent], dtype=torch.float32)
            inputs = (dummy_obs, dummy_h)
            in_names = ["obs", "hidden_in"]
            out_names = ["action", "hidden_out"]
        else:
            inputs = (dummy_obs,)
            in_names = ["obs"]
            out_names = ["action"]

        torch.onnx.export(
            model,
            inputs,
            str(copy_dir / f"{agent}.onnx"),
            input_names=in_names,
            output_names=out_names,
            opset_version=opset_version,
            dynamo=False,
        )

    return copy_dir


def export_shared_onnx(
    model: Any,
    task_id: str,
    out_dir: Path | str,
    *,
    copy_idx: int = 0,
    use_agent_id: bool = True,
    hidden_shape: tuple[int, ...] | None = None,
    opset_version: int = 17,
) -> Path:
    """Export a single shared PyTorch nn.Module into `<out_dir>/copy_<copy_idx>/policy.onnx`."""
    import torch

    task = get_task(task_id)
    copy_dir = Path(out_dir) / f"copy_{copy_idx}"
    copy_dir.mkdir(parents=True, exist_ok=True)

    model = model.eval()
    inputs: list[Any] = [torch.zeros(1, task.max_obs_dim, dtype=torch.float32)]
    in_names = ["obs"]
    out_names = ["action"]

    if use_agent_id:
        inputs.append(torch.zeros(1, len(task.agents), dtype=torch.float32))
        in_names.append("agent_id")

    if hidden_shape is not None:
        inputs.append(torch.zeros(*hidden_shape, dtype=torch.float32))
        in_names.append("hidden_in")
        out_names.append("hidden_out")

    out_path = copy_dir / "policy.onnx"
    torch.onnx.export(
        model,
        tuple(inputs),
        str(out_path),
        input_names=in_names,
        output_names=out_names,
        opset_version=opset_version,
        dynamo=False,
    )
    return out_path
