"""ONNX policy contract, strict validator, and single-threaded CPU runner."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from marl_arena.tasks import TaskSpec

MAX_POLICY_BYTES = 50 * 1024 * 1024  # 50 MB per ONNX file
ALLOWED_OP_DOMAINS = {"", "ai.onnx", "ai.onnx.ml"}
DEFAULT_MAX_STEP_MS = 5.0


class PolicyValidationError(ValueError):
    """Raised when an ONNX policy violates the MARL Arena contract."""


@dataclass
class AgentModelSpec:
    """Validated metadata for one loaded ONNX session."""

    path: Path
    sha256: str
    size_bytes: int
    obs_input_name: str
    obs_rank: int
    obs_dim: int
    action_output_name: str
    action_dim: int
    agent_id_input: tuple[str, str, tuple[int, ...]] | None = None
    # List of (in_name, out_name, concrete_shape)
    state_pairs: list[tuple[str, str, tuple[int, ...]]] = field(default_factory=list)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_shape(raw_shape: list[int | str | None]) -> tuple[int, ...]:
    """Resolve dynamic dimensions (strings/None) to 1 for single-step inference."""
    resolved: list[int] = []
    for dim in raw_shape:
        if isinstance(dim, int) and dim > 0:
            resolved.append(dim)
        else:
            resolved.append(1)
    return tuple(resolved)


def _create_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _validate_onnx_file(
    path: Path,
    expected_obs_dim: int,
    expected_action_dim: int,
    num_agents: int,
    is_shared: bool,
    max_bytes: int = MAX_POLICY_BYTES,
) -> tuple[ort.InferenceSession, AgentModelSpec]:
    if not path.is_file():
        raise PolicyValidationError(f"Policy file does not exist: {path}")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise PolicyValidationError(f"Policy file is empty: {path}")
    if size_bytes > max_bytes:
        raise PolicyValidationError(
            f"Policy file {path.name} is {size_bytes / (1024 * 1024):.1f} MB "
            f"(limit: {max_bytes / (1024 * 1024):.1f} MB)"
        )

    try:
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
    except Exception as exc:
        raise PolicyValidationError(f"Invalid ONNX model {path.name}: {exc}") from exc

    # Reject custom op domains so no custom native code can be invoked.
    for opset in model.opset_import:
        if opset.domain not in ALLOWED_OP_DOMAINS:
            raise PolicyValidationError(
                f"Disallowed ONNX op domain '{opset.domain}' in {path.name}"
            )
    for node in model.graph.node:
        if node.domain not in ALLOWED_OP_DOMAINS:
            raise PolicyValidationError(
                f"Disallowed node domain '{node.domain}' (op '{node.op_type}') in {path.name}"
            )

    try:
        session = _create_session(path)
    except Exception as exc:
        raise PolicyValidationError(
            f"Failed to load {path.name} in ONNX Runtime: {exc}"
        ) from exc

    inputs = {inp.name: inp for inp in session.get_inputs()}
    outputs = {out.name: out for out in session.get_outputs()}

    # 1. Locate observation input: prefer 'obs' or 'local_obs', else first input.
    if "obs" in inputs:
        obs_name = "obs"
    elif "local_obs" in inputs:
        obs_name = "local_obs"
    else:
        raise PolicyValidationError(
            f"{path.name}: missing required 'obs' (or 'local_obs') input. "
            f"Found inputs: {list(inputs)}"
        )

    obs_inp = inputs[obs_name]
    if obs_inp.type != "tensor(float)":
        raise PolicyValidationError(
            f"{path.name}: '{obs_name}' must be float32 (tensor(float)), got {obs_inp.type}"
        )
    obs_shape = _resolve_shape(obs_inp.shape)
    if len(obs_shape) not in (1, 2):
        raise PolicyValidationError(
            f"{path.name}: '{obs_name}' must have rank 1 or 2, got shape {obs_inp.shape}"
        )
    obs_dim = obs_shape[-1]
    if obs_dim != expected_obs_dim:
        raise PolicyValidationError(
            f"{path.name}: '{obs_name}' last dim is {obs_dim}, expected {expected_obs_dim}"
        )

    # 2. Locate action output: prefer 'action'.
    if "action" in outputs:
        action_name = "action"
    else:
        raise PolicyValidationError(
            f"{path.name}: missing required 'action' output. "
            f"Found outputs: {list(outputs)}"
        )
    act_out = outputs[action_name]
    if act_out.type != "tensor(float)":
        raise PolicyValidationError(
            f"{path.name}: '{action_name}' must be float32, got {act_out.type}"
        )
    act_shape = _resolve_shape(act_out.shape)
    if len(act_shape) not in (1, 2):
        raise PolicyValidationError(
            f"{path.name}: '{action_name}' must have rank 1 or 2, got shape {act_out.shape}"
        )
    act_dim = act_shape[-1]
    if act_dim != expected_action_dim:
        raise PolicyValidationError(
            f"{path.name}: '{action_name}' last dim is {act_dim}, expected {expected_action_dim}"
        )

    # 3. Optional agent_id input (for shared policies).
    agent_id_spec: tuple[str, str, tuple[int, ...]] | None = None
    if "agent_id" in inputs:
        aid_inp = inputs["agent_id"]
        aid_shape = _resolve_shape(aid_inp.shape)
        if aid_inp.type in ("tensor(int64)", "tensor(int32)"):
            if int(np.prod(aid_shape)) != 1:
                raise PolicyValidationError(
                    f"{path.name}: integer 'agent_id' must be scalar/[1]/[1,1], got {aid_inp.shape}"
                )
        elif aid_inp.type == "tensor(float)":
            if aid_shape[-1] != num_agents:
                raise PolicyValidationError(
                    f"{path.name}: float32 one-hot 'agent_id' last dim must be {num_agents}, "
                    f"got {aid_inp.shape}"
                )
        else:
            raise PolicyValidationError(
                f"{path.name}: unsupported 'agent_id' type {aid_inp.type}"
            )
        agent_id_spec = ("agent_id", aid_inp.type, aid_shape)
    elif is_shared and num_agents > 1:
        # Shared policy without agent_id is allowed (purely symmetric/blind policy).
        pass

    # 4. Optional recurrent hidden states: 'hidden_in'/'hidden_out' or 'state_in_k'/'state_out_k'.
    state_pairs: list[tuple[str, str, tuple[int, ...]]] = []
    consumed_inputs = {obs_name} | ({"agent_id"} if agent_id_spec else set())
    consumed_outputs = {action_name}

    if "hidden_in" in inputs:
        if "hidden_out" not in outputs:
            raise PolicyValidationError(
                f"{path.name}: 'hidden_in' input requires matching 'hidden_out' output"
            )
        h_inp = inputs["hidden_in"]
        if h_inp.type != "tensor(float)":
            raise PolicyValidationError(
                f"{path.name}: 'hidden_in' must be float32, got {h_inp.type}"
            )
        state_pairs.append(("hidden_in", "hidden_out", _resolve_shape(h_inp.shape)))
        consumed_inputs.add("hidden_in")
        consumed_outputs.add("hidden_out")

    for name in sorted(inputs):
        if name.startswith("state_in_"):
            suffix = name[len("state_in_") :]
            out_name = f"state_out_{suffix}"
            if out_name not in outputs:
                raise PolicyValidationError(
                    f"{path.name}: '{name}' requires matching '{out_name}' output"
                )
            s_inp = inputs[name]
            if s_inp.type != "tensor(float)":
                raise PolicyValidationError(
                    f"{path.name}: '{name}' must be float32, got {s_inp.type}"
                )
            state_pairs.append((name, out_name, _resolve_shape(s_inp.shape)))
            consumed_inputs.add(name)
            consumed_outputs.add(out_name)

    extra_inputs = set(inputs) - consumed_inputs
    if extra_inputs:
        raise PolicyValidationError(
            f"{path.name}: unrecognized ONNX inputs: {sorted(extra_inputs)}. "
            "Allowed: obs/local_obs, agent_id, hidden_in, state_in_*"
        )

    spec = AgentModelSpec(
        path=path,
        sha256=_sha256_file(path),
        size_bytes=size_bytes,
        obs_input_name=obs_name,
        obs_rank=len(obs_shape),
        obs_dim=obs_dim,
        action_output_name=action_name,
        action_dim=act_dim,
        agent_id_input=agent_id_spec,
        state_pairs=state_pairs,
    )
    return session, spec


class ONNXPolicyTeam:
    """Runs a validated team of ONNX policies (shared or per-agent) for one copy."""

    def __init__(
        self,
        task: TaskSpec,
        sessions: dict[str, ort.InferenceSession],
        specs: dict[str, AgentModelSpec],
        is_shared: bool,
        copy_name: str = "copy_0",
    ) -> None:
        self.task = task
        self.sessions = sessions
        self.specs = specs
        self.is_shared = is_shared
        self.copy_name = copy_name
        self._states: dict[str, dict[str, np.ndarray]] = {}
        self.reset()

    @property
    def is_recurrent(self) -> bool:
        return any(bool(s.state_pairs) for s in self.specs.values())

    @property
    def file_hashes(self) -> dict[str, str]:
        return {k: v.sha256 for k, v in self.specs.items()}

    def reset(self) -> None:
        """Zero-initialize recurrent hidden states at episode start."""
        self._states = {}
        for agent in self.task.agents:
            spec = self.specs[agent]
            self._states[agent] = {
                in_name: np.zeros(shape, dtype=np.float32)
                for in_name, _, shape in spec.state_pairs
            }

    def _build_feed(self, agent: str, agent_idx: int, obs: np.ndarray) -> dict[str, np.ndarray]:
        spec = self.specs[agent]
        obs_vec = np.asarray(obs, dtype=np.float32).reshape(-1)
        if obs_vec.shape[0] < spec.obs_dim:
            padded = np.zeros(spec.obs_dim, dtype=np.float32)
            padded[: obs_vec.shape[0]] = obs_vec
            obs_vec = padded
        elif obs_vec.shape[0] > spec.obs_dim:
            raise PolicyValidationError(
                f"Observation dim {obs_vec.shape[0]} exceeds policy input dim {spec.obs_dim}"
            )

        feed: dict[str, np.ndarray] = {
            spec.obs_input_name: obs_vec.reshape(1, spec.obs_dim)
            if spec.obs_rank == 2
            else obs_vec
        }

        if spec.agent_id_input is not None:
            aid_name, aid_type, aid_shape = spec.agent_id_input
            if aid_type == "tensor(int64)":
                feed[aid_name] = np.full(aid_shape, agent_idx, dtype=np.int64)
            elif aid_type == "tensor(int32)":
                feed[aid_name] = np.full(aid_shape, agent_idx, dtype=np.int32)
            else:
                one_hot = np.zeros(len(self.task.agents), dtype=np.float32)
                one_hot[agent_idx] = 1.0
                feed[aid_name] = one_hot.reshape(aid_shape)

        for in_name, _, _ in spec.state_pairs:
            feed[in_name] = self._states[agent][in_name]

        return feed

    def act(
        self, obs: dict[str, np.ndarray]
    ) -> tuple[dict[str, np.ndarray], float]:
        """Compute actions for all agents and return (actions, max_agent_ms)."""
        actions: dict[str, np.ndarray] = {}
        max_agent_ms = 0.0

        for idx, agent in enumerate(self.task.agents):
            spec = self.specs[agent]
            session = self.sessions[agent]
            feed = self._build_feed(agent, idx, obs[agent])
            output_names = [spec.action_output_name] + [
                out_name for _, out_name, _ in spec.state_pairs
            ]

            t0 = time.perf_counter()
            outs = session.run(output_names, feed)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if elapsed_ms > max_agent_ms:
                max_agent_ms = elapsed_ms

            raw_action = np.asarray(outs[0], dtype=np.float32).reshape(-1)
            expected_act_dim = self.task.action_dims[agent]
            action = raw_action[:expected_act_dim]

            if not np.all(np.isfinite(action)):
                raise PolicyValidationError(
                    f"Non-finite action produced by {agent} ({self.copy_name}): {action}"
                )

            actions[agent] = action

            for i, (in_name, _, _) in enumerate(spec.state_pairs):
                next_state = np.asarray(outs[i + 1], dtype=np.float32)
                if not np.all(np.isfinite(next_state)):
                    raise PolicyValidationError(
                        f"Non-finite hidden state produced by {agent} ({self.copy_name})"
                    )
                self._states[agent][in_name] = next_state

        return actions, max_agent_ms

    def warmup_and_benchmark(
        self,
        warmup_steps: int = 10,
        bench_steps: int = 50,
        max_step_ms: float = DEFAULT_MAX_STEP_MS,
    ) -> float:
        """Warm up ORT sessions and verify p95 per-agent inference latency."""
        self.reset()
        dummy_obs = {
            agent: np.zeros(self.task.obs_dims[agent], dtype=np.float32)
            for agent in self.task.agents
        }
        for _ in range(warmup_steps):
            self.act(dummy_obs)

        self.reset()
        latencies_ms: list[float] = []
        for _ in range(bench_steps):
            _, step_ms = self.act(dummy_obs)
            latencies_ms.append(step_ms)

        self.reset()
        p95_ms = float(np.percentile(latencies_ms, 95))
        if p95_ms > max_step_ms:
            raise PolicyValidationError(
                f"Policy {self.copy_name} exceeded per-agent latency limit: "
                f"p95={p95_ms:.2f} ms > {max_step_ms:.2f} ms"
            )
        return p95_ms


def _load_single_copy(
    path: Path,
    task: TaskSpec,
    copy_name: str,
    max_bytes: int = MAX_POLICY_BYTES,
) -> ONNXPolicyTeam:
    if path.is_file() and path.suffix == ".onnx":
        shared_path = path
        is_shared = True
    elif path.is_dir():
        shared_candidate = path / "policy.onnx"
        per_agent_candidates = [path / f"{agent}.onnx" for agent in task.agents]
        if shared_candidate.is_file():
            shared_path = shared_candidate
            is_shared = True
        elif all(p.is_file() for p in per_agent_candidates):
            shared_path = None
            is_shared = False
        else:
            missing = [p.name for p in per_agent_candidates if not p.is_file()]
            raise PolicyValidationError(
                f"Directory {path} must contain either 'policy.onnx' or all per-agent files "
                f"{[f'{a}.onnx' for a in task.agents]}. Missing: {missing}"
            )
    else:
        raise PolicyValidationError(f"Policy path not found: {path}")

    sessions: dict[str, ort.InferenceSession] = {}
    specs: dict[str, AgentModelSpec] = {}

    if is_shared:
        assert shared_path is not None
        session, spec = _validate_onnx_file(
            shared_path,
            expected_obs_dim=task.max_obs_dim,
            expected_action_dim=task.max_action_dim,
            num_agents=len(task.agents),
            is_shared=True,
            max_bytes=max_bytes,
        )
        for agent in task.agents:
            sessions[agent] = session
            specs[agent] = spec
    else:
        for agent in task.agents:
            agent_path = path / f"{agent}.onnx"
            session, spec = _validate_onnx_file(
                agent_path,
                expected_obs_dim=task.obs_dims[agent],
                expected_action_dim=task.action_dims[agent],
                num_agents=len(task.agents),
                is_shared=False,
                max_bytes=max_bytes,
            )
            sessions[agent] = session
            specs[agent] = spec

    return ONNXPolicyTeam(
        task=task,
        sessions=sessions,
        specs=specs,
        is_shared=is_shared,
        copy_name=copy_name,
    )


def load_policy_copies(
    policy_path: Path,
    task: TaskSpec,
    max_bytes: int = MAX_POLICY_BYTES,
) -> list[ONNXPolicyTeam]:
    """Load either a single policy copy or a directory of copy subdirectories."""
    policy_path = policy_path.expanduser().resolve()
    if not policy_path.exists():
        raise PolicyValidationError(f"Policy path does not exist: {policy_path}")

    if policy_path.is_file():
        return [_load_single_copy(policy_path, task, copy_name="copy_0", max_bytes=max_bytes)]

    # Check if top-level directory directly contains policy.onnx or agent_*.onnx
    direct_onnx = list(policy_path.glob("*.onnx"))
    if direct_onnx:
        return [_load_single_copy(policy_path, task, copy_name=policy_path.name, max_bytes=max_bytes)]

    # Otherwise treat subdirectories as independent copies (e.g. copy_0..copy_4)
    subdirs = sorted(p for p in policy_path.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not subdirs:
        raise PolicyValidationError(
            f"No .onnx files or copy subdirectories found in {policy_path}"
        )

    return [
        _load_single_copy(sub, task, copy_name=sub.name, max_bytes=max_bytes)
        for sub in subdirs
    ]
