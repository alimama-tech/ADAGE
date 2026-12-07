#!/usr/bin/env python3
"""Convert a JSON/YAML blueprint into a standalone Python module.

Reads a blueprint file, resolves all node dependencies via topological sort
(matching the framework's GraphExecutor logic), collects the source code of
every referenced operator (from lib/ and generated_lib/), and emits a single
self-contained Python file that defines a ``BlueprintModel(nn.Module)`` class.

At the end it prints a size comparison between the original JSON and the
generated Python file.

Usage:
    python3 -m blueprint_to_python path/to/blueprint.json
    python3 -m blueprint_to_python path/to/blueprint.json -o output.py
    python3 -m blueprint_to_python path/to/blueprint.json --extra-lib-dir path/to/workspace/run_xxx
"""

import argparse
import ast
import json
import os
import sys
import textwrap
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple


def load_blueprint(path: str) -> dict:
    """Load a blueprint JSON or YAML file, resolving !const string refs."""
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return _parse_const_refs(raw)
    else:
        import yaml
        class BlueprintLoader(yaml.SafeLoader):
            pass
        BlueprintLoader.add_constructor(
            "!const", lambda loader, node: "!const " + loader.construct_scalar(node)
        )
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.load(fh, Loader=BlueprintLoader)
        return _parse_const_refs(raw)


def _parse_const_refs(data: Any) -> Any:
    """Mark !const string refs but keep them as strings for codegen."""
    return data


def resolve_constants(raw: dict) -> dict:
    """Extract and coerce constants from the blueprint."""
    constants = raw.get("constants", {})
    result = {}
    for key, value in constants.items():
        if isinstance(value, str):
            try:
                result[key] = int(value)
                continue
            except ValueError:
                pass
            try:
                result[key] = float(value)
                continue
            except ValueError:
                pass
            lower = value.lower()
            if lower in ("true", "yes"):
                result[key] = True
                continue
            if lower in ("false", "no"):
                result[key] = False
                continue
        result[key] = value
    return result


def resolve_init_arg(value: Any, constants: dict) -> Any:
    """Resolve a single init_arg value, substituting !const refs."""
    if isinstance(value, str) and value.startswith("!const "):
        const_name = value[7:].strip()
        if const_name in constants:
            return constants[const_name]
        raise ValueError(f"Undefined constant: {const_name}")
    return value


def compute_topo_order(
    nodes: Dict[str, dict], train_inputs: List[str]
) -> List[str]:
    """Compute topological execution order using Kahn's algorithm.

    Matches GraphExecutor._compute_topo_order exactly.
    """
    node_names = list(nodes.keys())
    node_set = set(node_names)

    in_degree = {name: 0 for name in node_names}
    dependents: Dict[str, List[str]] = {name: [] for name in node_names}

    for node_name, node_def in nodes.items():
        for source_name in node_def.get("inputs", {}).values():
            base_name = source_name.split(".")[0].split("[")[0]
            if base_name in node_set and base_name != node_name:
                in_degree[node_name] += 1
                dependents[base_name].append(node_name)

    queue = deque(name for name in node_names if in_degree[name] == 0)
    order: List[str] = []

    while queue:
        node = queue.popleft()
        order.append(node)
        for dep in dependents[node]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                queue.append(dep)

    if len(order) != len(node_names):
        missing = set(node_names) - set(order)
        raise RuntimeError(f"Graph contains a cycle involving nodes: {missing}")

    return order


def _get_project_root() -> str:
    """Return the repository root."""
    return os.path.dirname(os.path.abspath(__file__))


def collect_operator_source(
    class_path: str,
    extra_lib_dirs: Optional[List[str]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Try to locate and read the source file for an operator class.

    Uses file-path resolution instead of importlib to avoid triggering
    heavy imports (e.g. torch/CUDA init) which can be very slow.

    Returns:
        Tuple of (source_code, source_file_path). Both None if not found.
    """
    if class_path.startswith("lib."):
        # e.g. "lib.modules.dt.dt_encoder.StateEncoder"
        # → file: lib/modules/dt/dt_encoder.py
        parts = class_path.rsplit(".", 1)  # ["lib.modules.dt.dt_encoder", "StateEncoder"]
        if len(parts) != 2:
            return None, None
        module_dotted = parts[0]  # "lib.modules.dt.dt_encoder"
        module_rel_path = module_dotted.replace(".", os.sep) + ".py"
        project_root = _get_project_root()
        source_file = os.path.join(project_root, module_rel_path)
        if os.path.exists(source_file):
            with open(source_file, "r", encoding="utf-8") as fh:
                return fh.read(), os.path.abspath(source_file)
        return None, None

    elif class_path.startswith("generated_lib."):
        parts = class_path.split(".")
        module_file = ".".join(parts[1:-1])
        class_name = parts[-1]
        module_file_path = module_file.replace(".", os.sep)
        for lib_dir in (extra_lib_dirs or []):
            gen_lib_dir = os.path.join(lib_dir, "generated_lib")
            # Try exact file name match first
            py_path = os.path.join(gen_lib_dir, f"{module_file_path}.py")
            if os.path.exists(py_path):
                with open(py_path, "r", encoding="utf-8") as fh:
                    return fh.read(), os.path.abspath(py_path)
            # Fuzzy fallback: scan all .py files in generated_lib/ for the
            # target class definition. Blueprint class_paths sometimes use
            # different naming conventions than the actual file names.
            if os.path.isdir(gen_lib_dir):
                for fname in os.listdir(gen_lib_dir):
                    if not fname.endswith(".py") or fname == "__init__.py":
                        continue
                    candidate = os.path.join(gen_lib_dir, fname)
                    with open(candidate, "r", encoding="utf-8") as fh:
                        content = fh.read()
                    if f"class {class_name}" in content:
                        return content, os.path.abspath(candidate)
        return None, None

    return None, None


def format_value(value: Any) -> str:
    """Format a Python value for source code output."""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return repr(value)
    return repr(value)


def collect_all_dependency_sources(
    nodes: Dict[str, dict],
    topo_order: List[str],
    extra_lib_dirs: Optional[List[str]] = None,
) -> Dict[str, str]:
    """Collect source file paths for all unique operators referenced in the graph.

    Returns:
        Dict mapping source file path to its content, deduplicated by path
        (multiple class_paths may reference the same .py file).
    """
    seen_class_paths: Set[str] = set()
    source_files: Dict[str, str] = {}  # path -> content

    for node_name in topo_order:
        class_path = nodes[node_name]["class_path"]
        if class_path in seen_class_paths:
            continue
        seen_class_paths.add(class_path)

        source_code, source_path = collect_operator_source(
            class_path, extra_lib_dirs
        )
        if source_code and source_path and source_path not in source_files:
            source_files[source_path] = source_code

    return source_files


# Template code appended to the generated assembled.py for standalone
# training helper. Uses the dependencies listed in requirements.txt.
_TRAINING_ENTRY_CODE = r'''
import ast
import os
import sys
import json
import random
import pickle
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

try:
    import scipy.special
except ImportError:
    scipy = None

try:
    from sklearn.linear_model import LinearRegression
except ImportError:
    LinearRegression = None


def set_global_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EpisodeReplayBuffer(Dataset):
    """Replay buffer that loads trajectory data from CSV."""

    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        data_path: str,
        max_ep_len: int = 48,
        scale: float = 100.0,
        K: int = 20,
        weighting_standard: str = "RW",
        alpha: float = 0.1,
        scale_action: bool = False,
    ):
        super().__init__()
        self.max_ep_len = max_ep_len
        self.scale = scale
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.alpha = alpha
        self.K = K
        self.scale_action = scale_action

        def safe_literal_eval(val):
            if pd.isna(val):
                return val
            try:
                return ast.literal_eval(val)
            except (ValueError, SyntaxError):
                return val

        training_data = pd.read_csv(data_path)
        training_data["state"] = training_data["state"].apply(safe_literal_eval)
        training_data["next_state"] = training_data["next_state"].apply(safe_literal_eval)

        self.states, self.rewards, self.actions = [], [], []
        self.returns, self.traj_lens, self.dones = [], [], []
        state, reward, action, dones = [], [], [], []

        for _, row in training_data.iterrows():
            state.append(row["state"])
            reward.append(row["reward"])
            action.append(row["action"])
            dones.append(row["done"])
            if row["done"]:
                if len(state) != 1:
                    self.states.append(np.array(state))
                    self.rewards.append(np.expand_dims(np.array(reward), axis=1))
                    self.actions.append(np.expand_dims(np.array(action), axis=1))
                    self.returns.append(sum(reward))
                    self.traj_lens.append(len(state))
                    self.dones.append(np.array(dones))
                state, reward, action, dones = [], [], [], []

        self.traj_lens = np.array(self.traj_lens)
        self.returns = np.array(self.returns)

        tmp_states = np.concatenate(self.states, axis=0)
        self.state_mean = np.mean(tmp_states, axis=0)
        self.state_std = np.std(tmp_states, axis=0) + 1e-6

        self.trajectories = []
        for i in range(len(self.states)):
            self.trajectories.append({
                "observations": self.states[i],
                "actions": self.actions[i],
                "rewards": self.rewards[i],
                "dones": self.dones[i],
            })

        self.pct_traj = 1.0
        num_timesteps = max(int(self.pct_traj * sum(self.traj_lens)), 1)
        sorted_inds = np.argsort(self.returns)
        num_trajectories = 1
        timesteps = self.traj_lens[sorted_inds[-1]]
        ind = len(self.trajectories) - 2
        while ind >= 0 and timesteps + self.traj_lens[sorted_inds[ind]] <= num_timesteps:
            timesteps += self.traj_lens[sorted_inds[ind]]
            num_trajectories += 1
            ind -= 1
        self.sorted_inds = sorted_inds[-num_trajectories:]

        self.normalized_returns = (
            (self.returns[self.sorted_inds] - self.returns.min())
            / (np.ptp(self.returns) + 1e-8)
        )

        if weighting_standard == "RW" and scipy is not None:
            self.p_sample = scipy.special.softmax(self.normalized_returns / self.alpha)
        elif weighting_standard == "AW" and scipy is not None and LinearRegression is not None:
            s0 = np.stack(
                [e["observations"][0] for e in self.trajectories]
            )[self.sorted_inds]
            V = LinearRegression().fit(s0, self.normalized_returns).predict(s0)
            A = self.normalized_returns - V
            self.p_sample = scipy.special.softmax(A / self.alpha)
        elif weighting_standard == "LW":
            self.p_sample = (
                self.traj_lens[self.sorted_inds]
                / sum(self.traj_lens[self.sorted_inds])
            )
        else:
            self.p_sample = np.ones(len(self.sorted_inds)) / len(self.sorted_inds)

    def __len__(self):
        return len(self.sorted_inds)

    def __getitem__(self, index):
        traj = self.trajectories[int(self.sorted_inds[index])]
        max_start_t = traj["rewards"].shape[0] - self.K
        start_t = random.randint(0, max(max_start_t, 0))

        s = traj["observations"][start_t : start_t + self.K]
        a = traj["actions"][start_t : start_t + self.K]
        r = traj["rewards"][start_t : start_t + self.K].reshape(-1, 1)
        d = traj.get("terminals", traj["dones"])[start_t : start_t + self.K]
        timesteps = np.arange(start_t, start_t + s.shape[0])
        timesteps = np.clip(timesteps, 0, self.max_ep_len - 1)

        rtg = self._discount_cumsum(traj["rewards"][start_t:], gamma=1.0)[
            : s.shape[0] + 1
        ].reshape(-1, 1)
        if rtg.shape[0] <= s.shape[0]:
            rtg = np.concatenate([rtg, np.zeros((1, 1))], axis=0)

        tlen = s.shape[0]
        s = np.concatenate([np.zeros((self.K - tlen, self.state_dim)), s], axis=0)
        s = (s - self.state_mean) / self.state_std
        a = np.concatenate(
            [np.ones((self.K - tlen, self.act_dim)) * -10.0, a], axis=0
        )
        if self.scale_action:
            a = a / self.scale
        r = np.concatenate([np.zeros((self.K - tlen, 1)), r], axis=0) / self.scale
        d = np.concatenate([np.ones((self.K - tlen)) * 2, d], axis=0)
        rtg = np.concatenate(
            [np.zeros((self.K - tlen, 1)), rtg], axis=0
        ) / self.scale
        timesteps = np.concatenate([np.zeros((self.K - tlen)), timesteps], axis=0)
        mask = np.concatenate([np.zeros((self.K - tlen)), np.ones(tlen)], axis=0)

        return (
            torch.from_numpy(s).float(),
            torch.from_numpy(a).float(),
            torch.from_numpy(r).float(),
            torch.from_numpy(d).long(),
            torch.from_numpy(rtg).float(),
            torch.from_numpy(timesteps).long(),
            torch.from_numpy(mask),
        )

    def _discount_cumsum(self, x, gamma=1.0):
        out = np.zeros_like(x)
        out[-1] = x[-1]
        for t in reversed(range(x.shape[0] - 1)):
            out[t] = x[t] + gamma * out[t + 1]
        return out


def train(
    data_path: str,
    save_dir: str = "results",
    num_steps: int = 2000,
    batch_size: int = 64,
    lr: float = 0.0001,
    weight_decay: float = 0.0001,
    grad_clip: float = 0.25,
    warmup_steps: int = 10000,
    seed: int = 1,
    device: str = "cuda",
    weighting: str = "RW",
    alpha: float = 0.1,
):
    """Train the BlueprintModel on offline trajectory data.

    Args:
        data_path: Path to training CSV file.
        save_dir: Directory to save model checkpoints.
        num_steps: Number of training iterations.
        batch_size: Training batch size.
        lr: Learning rate.
        weight_decay: AdamW weight decay.
        grad_clip: Gradient clipping norm.
        warmup_steps: Linear warmup steps for LR scheduler.
        seed: Random seed.
        device: 'cuda' or 'cpu'.
        weighting: Sampling strategy ('RW', 'AW', 'LW', 'uniform').
        alpha: Temperature for weighted sampling.

    Returns:
        Tuple of (model, save_path, training_stats).
    """
    # The standalone helper supports one optimization stage. Use the framework
    # trainer for multi-stage graphs rather than silently changing their method.
    if len(TRAINING_STAGES) > 1:
        raise NotImplementedError(
            "Standalone train() supports one training stage; use runner.evolve_runner "
            "for multi-stage blueprints. BlueprintModel.forward() is still available."
        )
    if TRAINING_STAGES:
        loss_key = TRAINING_STAGES[0]["loss_node"]
    else:
        loss_outputs = [name for name in TRAIN_OUTPUTS if "loss" in name.lower()]
        if len(loss_outputs) != 1:
            raise ValueError("Declare one training stage with an explicit loss_node")
        loss_key = loss_outputs[0]

    set_global_seed(seed)
    os.makedirs(save_dir, exist_ok=True)

    state_dim = CONSTANTS.get("state_dim", 16)
    act_dim = CONSTANTS.get("act_dim", 1)
    context_length = CONSTANTS.get("context_length", 20)
    max_ep_len = CONSTANTS.get("max_ep_len", 48)
    scale = CONSTANTS.get("scale", 100)

    # Build replay buffer
    replay_buffer = EpisodeReplayBuffer(
        state_dim=state_dim,
        act_dim=act_dim,
        data_path=data_path,
        max_ep_len=max_ep_len,
        scale=scale,
        K=context_length,
        weighting_standard=weighting,
        alpha=alpha,
        scale_action=CONSTANTS.get("scale_action", False),
    )
    print(f"[INFO] Loaded {len(replay_buffer.trajectories)} trajectories from {data_path}")

    # Build model
    model = BlueprintModel().to(device)
    if TRAINING_STAGES:
        trainable_nodes = set(TRAINING_STAGES[0]["trainable_nodes"])
        for node_name, node in model.named_children():
            for parameter in node.parameters():
                parameter.requires_grad_(node_name in trainable_nodes)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr, weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda steps: min((steps + 1) / warmup_steps, 1)
    )

    # DataLoader with weighted sampling
    sampler = WeightedRandomSampler(
        replay_buffer.p_sample,
        num_samples=num_steps * batch_size,
        replacement=True,
    )
    dataloader = DataLoader(replay_buffer, sampler=sampler, batch_size=batch_size)

    # Save normalization stats
    with open(os.path.join(save_dir, "normalize_dict.pkl"), "wb") as f:
        pickle.dump({
            "state_mean": replay_buffer.state_mean,
            "state_std": replay_buffer.state_std,
        }, f)

    config = {
        "state_dim": state_dim,
        "act_dim": act_dim,
        "context_length": context_length,
        "max_ep_len": max_ep_len,
        "scale": scale,
        "seed": seed,
        "num_steps": num_steps,
        "batch_size": batch_size,
        "lr": lr,
        "state_mean": replay_buffer.state_mean.tolist(),
        "state_std": replay_buffer.state_std.tolist(),
    }
    with open(os.path.join(save_dir, "param.json"), "w") as f:
        json.dump(config, f, indent=2)

    # Training loop
    model.train()
    losses = []

    for i, (states, actions, rewards, dones, rtg, timesteps, attention_mask) in enumerate(dataloader):
        states = states.to(device)
        actions = actions.to(device)
        rewards = rewards.to(device)
        dones = dones.to(device)
        rtg = rtg.to(device)
        timesteps = timesteps.to(device)
        attention_mask = attention_mask.to(device)

        inputs = {
            "states": states,
            "actions": actions,
            "rewards": rewards,
            "dones": dones,
            "returns_to_go": rtg[:, :-1],
            "timesteps": timesteps,
            "attention_mask": attention_mask,
            "expanded_attention_mask": attention_mask.repeat_interleave(3, dim=1),
        }
        outputs = model(**{name: inputs[name] for name in TRAIN_INPUTS})

        loss = outputs[loss_key]
        if loss.numel() != 1:
            loss = loss.mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        loss_val = loss.detach().cpu().item()
        losses.append(loss_val)

        if (i + 1) % 200 == 0:
            print(f"[INFO] Step {i + 1}/{num_steps}  Loss: {loss_val:.6f}")

    # Save final model
    save_path = os.path.join(save_dir, f"model_seed_{seed}_step_{num_steps}.pt")
    torch.save(model.state_dict(), save_path)
    print(f"[INFO] Training complete. Model saved to {save_path}")

    training_stats = {
        "loss_start": losses[0] if losses else 0,
        "loss_end": losses[-1] if losses else 0,
        "loss_min": min(losses) if losses else 0,
    }
    with open(os.path.join(save_dir, "training_stats.json"), "w") as f:
        json.dump(training_stats, f, indent=2)

    return model, save_path, training_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the assembled blueprint model."
    )
    parser.add_argument(
        "--data_path", type=str, required=True,
        help="Path to training data CSV file",
    )
    parser.add_argument(
        "--save_dir", type=str, default="results",
        help="Directory to save model checkpoints and results",
    )
    parser.add_argument(
        "--num_steps", type=int, default=2000,
        help="Number of training steps",
    )
    parser.add_argument(
        "--batch_size", type=int, default=64,
        help="Training batch size",
    )
    parser.add_argument(
        "--lr", type=float, default=0.0001,
        help="Learning rate",
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.0001,
        help="AdamW weight decay",
    )
    parser.add_argument(
        "--grad_clip", type=float, default=0.25,
        help="Gradient clipping norm",
    )
    parser.add_argument(
        "--warmup_steps", type=int, default=10000,
        help="LR warmup steps",
    )
    parser.add_argument(
        "--seed", type=int, default=1,
        help="Random seed",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device: 'cuda' or 'cpu'",
    )
    parser.add_argument(
        "--weighting", type=str, default="RW",
        choices=["RW", "AW", "LW", "uniform"],
        help="Sampling strategy for replay buffer",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.1,
        help="Temperature for weighted sampling",
    )
    args = parser.parse_args()

    model, save_path, stats = train(
        data_path=args.data_path,
        save_dir=args.save_dir,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_steps=args.warmup_steps,
        seed=args.seed,
        device=args.device,
        weighting=args.weighting,
        alpha=args.alpha,
    )

    print(f"\n{'=' * 60}")
    print(f"  Training Results")
    print(f"{'=' * 60}")
    print(f"  Loss start: {stats['loss_start']:.6f}")
    print(f"  Loss end:   {stats['loss_end']:.6f}")
    print(f"  Loss min:   {stats['loss_min']:.6f}")
    print(f"  Model:      {save_path}")
    print(f"{'=' * 60}")
'''


def _strip_module_preamble(source: str) -> str:
    """Remove the module docstring and relocate future imports.

    Imports, constants and helper functions are dependencies of the operator
    classes and must remain in the exported module.
    """
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for index, node in enumerate(tree.body):
        is_docstring = (
            index == 0 and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        )
        is_future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
        if is_docstring or is_future:
            for line in range(node.lineno - 1, node.end_lineno):
                lines[line] = "\n"
    return "".join(lines)


def _input_resolver_source() -> str:
    """Inline the executor's resolver without importing torch during export."""
    path = os.path.join(_get_project_root(), "executor", "graph_executor.py")
    with open(path, "r", encoding="utf-8") as source:
        text = source.read()
    tree = ast.parse(text)
    executor = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GraphExecutor")
    resolver = next(node for node in executor.body if isinstance(node, ast.FunctionDef) and node.name == "_resolve_input_source")
    return textwrap.dedent("".join(text.splitlines(keepends=True)[resolver.lineno - 1:resolver.end_lineno]))


def generate_python_code(
    blueprint_path: str,
    extra_lib_dirs: Optional[List[str]] = None,
) -> str:
    """Generate a fully standalone Python module from a blueprint file.

    The output file inlines operator classes from lib/modules/ and
    generated_lib/. Its training helper uses the dependencies listed in
    requirements.txt. No project-internal imports are generated.
    """
    raw = load_blueprint(blueprint_path)
    constants = resolve_constants(raw)
    meta = raw.get("meta", {})
    graph = raw.get("graph", {})
    train_section = graph.get("train", {})
    train_inputs = train_section.get("inputs", [])
    train_outputs = train_section.get("outputs", [])
    nodes = graph.get("nodes", {})
    training_stages = graph.get("training_stages", [])
    # Stage losses need not be listed as public graph outputs.
    train_outputs = list(train_outputs)
    for stage in training_stages:
        if stage["loss_node"] not in train_outputs:
            train_outputs.append(stage["loss_node"])

    topo_order = compute_topo_order(nodes, train_inputs)

    # Collect all unique module files referenced — both lib.modules and
    # generated_lib sources are inlined to produce a fully standalone file.
    seen_modules: Set[str] = set()
    lib_operator_sources: Dict[str, str] = {}  # lib.modules.* sources
    generated_operator_sources: Dict[str, str] = {}  # generated_lib.* sources
    seen_source_files: Set[str] = set()  # deduplicate by file path

    for node_name in topo_order:
        node_def = nodes[node_name]
        class_path = node_def["class_path"]
        if class_path in seen_modules:
            continue
        seen_modules.add(class_path)

        # Collect source for ALL operators (both lib and generated_lib)
        source, source_path = collect_operator_source(class_path, extra_lib_dirs)
        if source and source_path and source_path not in seen_source_files:
            seen_source_files.add(source_path)
            if class_path.startswith("generated_lib."):
                generated_operator_sources[class_path] = source
            elif class_path.startswith("lib."):
                lib_operator_sources[class_path] = source

    # Build the Python code
    lines: List[str] = []

    # Header
    algo_name = meta.get("algorithm_name", "unknown")
    description = meta.get("description", "")
    lines.append(f'"""Auto-generated standalone Python module from blueprint: {algo_name}')
    lines.append("")
    lines.append("All operator classes are inlined; no project-internal imports are needed.")
    lines.append("The training helper uses the packages listed in requirements.txt.")
    if description:
        wrapped = description[:200] + ("..." if len(description) > 200 else "")
        lines.append(f"\n{wrapped}")
    lines.append(f'\nGenerated from: {os.path.basename(blueprint_path)}')
    lines.append('"""')
    lines.append("")

    lines.append("from __future__ import annotations")
    lines.append("")
    # Shared imports for the built-in operators.
    lines.append("import math")
    lines.append("")
    lines.append("import torch")
    lines.append("import torch.nn as nn")
    lines.append("import torch.nn.functional as F")
    lines.append("from collections import OrderedDict")
    lines.append("from typing import Any, Dict, List, Tuple")
    lines.append("")
    lines.append("")
    lines.append(_input_resolver_source())
    lines.append("")

    # Inline lib.modules operator sources
    if lib_operator_sources:
        lines.append("# " + "=" * 70)
        lines.append("# Library Operators (from lib/modules/)")
        lines.append("# " + "=" * 70)
        lines.append("")
        for class_path, source in lib_operator_sources.items():
            lines.append(f"# --- Source: {class_path} ---")
            # Preserve dependencies while omitting the module docstring.
            cleaned = _strip_module_preamble(source)
            lines.append(cleaned.rstrip())
            lines.append("")
        lines.append("")

    # Inline generated_lib operator sources
    if generated_operator_sources:
        lines.append("# " + "=" * 70)
        lines.append("# Generated Operators (from generated_lib/)")
        lines.append("# " + "=" * 70)
        lines.append("")
        for class_path, source in generated_operator_sources.items():
            lines.append(f"# --- Source: {class_path} ---")
            cleaned = _strip_module_preamble(source)
            lines.append(cleaned.rstrip())
            lines.append("")
        lines.append("")

    # Constants
    lines.append("# " + "=" * 70)
    lines.append("# Constants")
    lines.append("# " + "=" * 70)
    lines.append("")
    lines.append("CONSTANTS = {")
    for key, value in constants.items():
        lines.append(f"    {repr(key)}: {format_value(value)},")
    lines.append("}")
    lines.append("")
    lines.append("")

    # BlueprintModel class
    lines.append("# " + "=" * 70)
    lines.append("# BlueprintModel")
    lines.append("# " + "=" * 70)
    lines.append("")
    lines.append("class BlueprintModel(nn.Module):")
    lines.append(f'    """Blueprint-assembled model: {algo_name}')
    lines.append("")
    lines.append(f"    Train inputs: {train_inputs}")
    lines.append(f"    Train outputs: {train_outputs}")
    lines.append(f"    Nodes: {len(nodes)}")
    lines.append(f"    Execution order: {topo_order}")
    lines.append('    """')
    lines.append("")

    # __init__
    # IMPORTANT: Module instantiation order must match GraphExecutor._build_graph()
    # which iterates blueprint.nodes.items() in JSON declaration order (not topo order).
    # This ensures identical PyTorch RNG consumption → identical initial weights.
    json_declaration_order = list(nodes.keys())

    lines.append("    def __init__(self):")
    lines.append("        super().__init__()")
    lines.append("")

    for node_name in json_declaration_order:
        node_def = nodes[node_name]
        class_path = node_def["class_path"]
        class_name = class_path.rsplit(".", 1)[-1]
        init_args = node_def.get("init_args", {})

        # Resolve init_args
        resolved_args = {}
        for arg_key, arg_val in init_args.items():
            resolved_args[arg_key] = resolve_init_arg(arg_val, constants)

        # Format init call
        if resolved_args:
            arg_strs = [
                f"{k}={format_value(v)}" for k, v in resolved_args.items()
            ]
            args_formatted = ", ".join(arg_strs)
            lines.append(
                f"        self.{node_name} = {class_name}({args_formatted})"
            )
        else:
            lines.append(f"        self.{node_name} = {class_name}()")

    lines.append("")

    # forward
    lines.append("    def forward(")
    lines.append("        self,")
    # Code-mode callers supply the standard seven DT inputs. Derive the
    # optional expanded mask for exported graphs that also declare it.
    derive_expanded_mask = (
        "attention_mask" in train_inputs and "expanded_attention_mask" in train_inputs
    )
    required_inputs = [name for name in train_inputs
                       if not (derive_expanded_mask and name == "expanded_attention_mask")]
    for input_name in required_inputs:
        lines.append(f"        {input_name}: torch.Tensor,")
    if derive_expanded_mask:
        lines.append("        expanded_attention_mask: torch.Tensor = None,")
    lines.append("    ) -> Dict[str, torch.Tensor]:")
    lines.append('        """Execute the computation graph."""')
    lines.append("")
    if derive_expanded_mask:
        lines.append("        if expanded_attention_mask is None:")
        lines.append("            expanded_attention_mask = attention_mask.repeat_interleave(3, dim=1)")
        lines.append("")
    lines.append("        # Data dict holds all intermediate results")
    lines.append("        data = {")
    for input_name in train_inputs:
        lines.append(f"            {repr(input_name)}: {input_name},")
    lines.append("        }")
    lines.append("")

    # Execute nodes in topological order
    for node_name in topo_order:
        node_def = nodes[node_name]
        input_mapping = node_def.get("inputs", {})

        lines.append(f"        # Node: {node_name}")
        lines.append(f"        #   class: {node_def['class_path']}")

        if input_mapping:
            # Build the kwargs dict
            kwarg_parts = []
            for param_name, source_name in input_mapping.items():
                kwarg_parts.append(
                    f"{param_name}=_resolve_input_source({source_name!r}, data, {node_name!r}, {param_name!r})"
                )
            kwargs_str = ", ".join(kwarg_parts)
            lines.append(
                f"        data[{repr(node_name)}] = "
                f"self.{node_name}({kwargs_str})"
            )
        else:
            lines.append(
                f"        data[{repr(node_name)}] = self.{node_name}()"
            )
        lines.append("")

    # Return outputs
    if train_outputs:
        lines.append("        return {")
        for output_name in train_outputs:
            lines.append(
                f"            {output_name!r}: _resolve_input_source({output_name!r}, data, 'outputs', {output_name!r}),"
            )
        lines.append("        }")
    else:
        lines.append("        return data")
    lines.append("")

    lines.append(f"TRAIN_INPUTS = {train_inputs!r}")
    lines.append(f"TRAIN_OUTPUTS = {train_outputs!r}")
    # Training stages info
    if training_stages:
        lines.append("")
        lines.append("# " + "=" * 70)
        lines.append("# Training Stages")
        lines.append("# " + "=" * 70)
        lines.append("")
        lines.append("TRAINING_STAGES = [")
        for stage in training_stages:
            lines.append("    {")
            lines.append(f"        {repr('name')}: {repr(stage['name'])},")
            lines.append(
                f"        {repr('loss_node')}: {repr(stage['loss_node'])},"
            )
            lines.append(
                f"        {repr('trainable_nodes')}: {stage['trainable_nodes']},"
            )
            if "checkpoint_prefix" in stage:
                lines.append(
                    f"        {repr('checkpoint_prefix')}: "
                    f"{repr(stage['checkpoint_prefix'])},"
                )
            lines.append("    },")
        lines.append("]")
        lines.append("")
    else:
        lines.append("TRAINING_STAGES = []")

    # Add the standalone single-stage training helper
    lines.append("")
    lines.append("# " + "=" * 70)
    lines.append("# Standalone Training")
    lines.append("# " + "=" * 70)
    lines.append("")
    lines.append(_TRAINING_ENTRY_CODE)

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Convert a blueprint JSON/YAML to a standalone Python module."
    )
    parser.add_argument(
        "blueprint",
        help="Path to the blueprint JSON or YAML file"
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output Python file path (default: <blueprint_dir>/assembled.py)"
    )
    parser.add_argument(
        "--extra-lib-dir",
        nargs="*",
        default=None,
        help="Additional directories containing generated_lib/ for operator sources"
    )
    args = parser.parse_args()

    blueprint_path = os.path.abspath(args.blueprint)
    if not os.path.exists(blueprint_path):
        print(f"Error: Blueprint not found: {blueprint_path}")
        sys.exit(1)

    # Auto-detect extra_lib_dirs from blueprint location
    extra_lib_dirs = args.extra_lib_dir or []
    blueprint_dir = os.path.dirname(blueprint_path)

    # Check for generated_lib in the blueprint's directory
    if os.path.isdir(os.path.join(blueprint_dir, "generated_lib")):
        extra_lib_dirs.append(blueprint_dir)

    # Check parent directories (workspace run level)
    parent_dir = os.path.dirname(blueprint_dir)
    while parent_dir and parent_dir != os.path.dirname(parent_dir):
        gen_lib = os.path.join(parent_dir, "generated_lib")
        if os.path.isdir(gen_lib):
            extra_lib_dirs.append(parent_dir)
            break
        parent_dir = os.path.dirname(parent_dir)

    # Generate Python code
    python_code = generate_python_code(blueprint_path, extra_lib_dirs)

    # Determine output path
    output_path = args.output
    if output_path is None:
        output_path = os.path.join(blueprint_dir, "assembled.py")

    # Write output
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(python_code)

    # Collect all dependency source files for comprehensive size comparison
    raw = load_blueprint(blueprint_path)
    graph = raw.get("graph", {})
    nodes = graph.get("nodes", {})
    train_inputs = graph.get("train", {}).get("inputs", [])
    topo_order = compute_topo_order(nodes, train_inputs)
    dep_sources = collect_all_dependency_sources(
        nodes, topo_order, extra_lib_dirs
    )

    # Size comparison
    json_size = os.path.getsize(blueprint_path)
    python_assembled_size = os.path.getsize(output_path)
    dep_total_size = sum(len(src.encode("utf-8")) for src in dep_sources.values())
    dep_total_lines = sum(src.count("\n") + 1 for src in dep_sources.values())
    python_total_size = python_assembled_size + dep_total_size
    json_lines = sum(1 for _ in open(blueprint_path, encoding="utf-8"))
    python_assembled_lines = sum(1 for _ in open(output_path, encoding="utf-8"))
    python_total_lines = python_assembled_lines + dep_total_lines

    print("=" * 60)
    print("  Blueprint → Python Conversion Complete")
    print("=" * 60)
    print()
    print(f"  Input:  {blueprint_path}")
    print(f"  Output: {output_path}")
    print()
    print("  Size Comparison:")
    print(f"    JSON blueprint:      {json_size:>8,} bytes  ({json_lines:>5,} lines)")
    print(f"    Python assembled:    {python_assembled_size:>8,} bytes  ({python_assembled_lines:>5,} lines)")
    print()
    print(f"  Dependency Sources ({len(dep_sources)} unique files):")
    for dep_path, dep_src in sorted(dep_sources.items()):
        dep_bytes = len(dep_src.encode("utf-8"))
        dep_lines = dep_src.count("\n") + 1
        short_path = os.path.relpath(dep_path, _get_project_root())
        print(f"    {short_path:<55s} {dep_bytes:>6,} bytes  ({dep_lines:>4,} lines)")
    print(f"    {'─' * 55} {'─' * 6}─{'─' * 5}──{'─' * 4}─{'─' * 6}")
    print(f"    {'Dependencies total':<55s} {dep_total_size:>6,} bytes  ({dep_total_lines:>4,} lines)")
    print()
    print(f"  Total Python (assembled + dependencies):")
    print(f"    {python_total_size:>8,} bytes  ({python_total_lines:>5,} lines)")
    print()
    print(
        f"  Ratio:  Python total is {python_total_size / json_size:.1f}x "
        f"{'larger' if python_total_size > json_size else 'smaller'} than JSON"
    )
    print()


if __name__ == "__main__":
    main()
