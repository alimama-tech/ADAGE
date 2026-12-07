"""Train and evaluate blueprint-defined algorithms.

Universal evaluation entry point for blueprint-defined algorithms.

1. Parse blueprint (JSON or YAML)
2. Build model via GraphExecutor
3. Train using blueprint procedures + EpisodeReplayBuffer
4. Evaluate on the configured AuctionNet offline traffic data
5. Report structured training and evaluation metrics

Usage:
    python -m evaluation.evaluate --config task/auctionnet/evolve_config.yaml \\
        --blueprint path/to/run/generations/gen_0/blueprint.json \\
        --results_dir path/to/results

The blueprint must already contain its environment dimensions. Use
runner.evolve_runner to initialize and run the supplied seed blueprint.
"""

import argparse
import ast
import json
import logging
import math as _math
import os
import pickle
import random
import sys
import tempfile
import multiprocessing
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# ---------------------------------------------------------------------------
# Resolve project paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
AUCTIONNET_ROOT = os.environ.get("AUCTIONNET_ROOT", "").strip() or os.path.join(
    REPO_ROOT, "auctionnet_env"
)
DEFAULT_TRAIN_DATA_PATH = os.path.join(
    AUCTIONNET_ROOT, "data", "trajectory", "trajectory_data_all.csv"
)

logger = logging.getLogger("blueprint_eval")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        "[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(handler)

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


# ============================================================================
# Episode Replay Buffer
# ============================================================================

class EpisodeReplayBuffer(Dataset):
    """Replay buffer with a versioned cache tied to its source CSV."""

    _CACHE_VERSION = 1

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
        scale_action: bool = True,
    ):
        super().__init__()
        self.max_ep_len = max_ep_len
        self.scale = scale
        self.scale_action = scale_action
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.alpha = alpha
        self.K = K

        data_path = os.fspath(data_path)
        self._cache_source_signature = self._source_signature(data_path)
        cache_path = data_path + ".traj_cache_offset.pkl"
        cache_loaded = False
        if os.path.isfile(cache_path):
            try:
                cache_loaded = self._load_from_cache(cache_path)
            except (OSError, EOFError, pickle.UnpicklingError, KeyError,
                    TypeError, ValueError, AttributeError, ImportError) as exc:
                logger.warning("Cannot use trajectory cache %s: %s; rebuilding", cache_path, exc)
        if not cache_loaded:
            self._load_from_csv(data_path)

        # Do not publish a cache for a different version of a changing CSV.
        if self._source_signature(data_path) != self._cache_source_signature:
            raise RuntimeError("Training CSV changed while loading; retry with a stable source file")
        if not cache_loaded:
            self._save_cache(cache_path)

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

        if weighting_standard == "RW":
            self.p_sample = scipy.special.softmax(self.normalized_returns / self.alpha)
        elif weighting_standard == "AW":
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
        elif weighting_standard == "uniform":
            self.p_sample = np.ones(len(self.sorted_inds)) / len(self.sorted_inds)
        else:
            logger.warning(
                f"Unknown weighting_standard '{weighting_standard}', "
                f"falling back to uniform"
            )
            self.p_sample = np.ones(len(self.sorted_inds)) / len(self.sorted_inds)

    @staticmethod
    def _source_signature(data_path: str) -> Dict[str, Any]:
        """Identify a CSV without rereading the full dataset on every load."""
        source = os.path.realpath(os.path.abspath(data_path))
        stat = os.stat(source)
        return {
            "path": source,
            "device": stat.st_dev,
            "inode": stat.st_ino,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns,
        }

    def _load_from_cache(self, cache_path: str) -> bool:
        """Load only a current-format cache matching the source CSV."""
        logger.info(f"Loading trajectory cache: {cache_path}")
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
        if (not isinstance(cache, dict)
                or cache.get("cache_version") != self._CACHE_VERSION
                or cache.get("source_signature") != self._cache_source_signature):
            logger.info("Ignoring stale or legacy trajectory cache: %s", cache_path)
            return False
        self.trajectories = cache["trajectories"]
        self.traj_lens = cache["traj_lens"]
        self.returns = cache["returns"]
        self.state_mean = cache["state_mean"]
        self.state_std = cache["state_std"]
        logger.info(
            f"Cache loaded: {len(self.trajectories)} trajectories"
        )
        return True

    def _load_from_csv(self, data_path: str):
        """Parse trajectory data from a raw CSV file."""
        logger.info(f"Parsing CSV (no valid cache): {data_path}")

        def safe_literal_eval(val):
            if pd.isna(val):
                return val
            try:
                return ast.literal_eval(val)
            except (ValueError, SyntaxError):
                return val

        training_data = pd.read_csv(data_path)
        training_data["state"] = training_data["state"].apply(safe_literal_eval)
        training_data["next_state"] = training_data["next_state"].apply(
            safe_literal_eval
        )

        states, rewards, actions = [], [], []
        returns, traj_lens, dones_list = [], [], []
        state, reward, action, dones = [], [], [], []

        for _, row in training_data.iterrows():
            state.append(row["state"])
            reward.append(row["reward"])
            action.append(row["action"])
            dones.append(row["done"])
            if row["done"]:
                if len(state) != 1:
                    states.append(np.array(state))
                    rewards.append(
                        np.expand_dims(np.array(reward), axis=1)
                    )
                    actions.append(
                        np.expand_dims(np.array(action), axis=1)
                    )
                    returns.append(sum(reward))
                    traj_lens.append(len(state))
                    dones_list.append(np.array(dones))
                state, reward, action, dones = [], [], [], []

        self.traj_lens = np.array(traj_lens)
        self.returns = np.array(returns)

        tmp_states = np.concatenate(states, axis=0)
        self.state_mean = np.mean(tmp_states, axis=0)
        self.state_std = np.std(tmp_states, axis=0) + 1e-6

        self.trajectories = []
        for i in range(len(states)):
            self.trajectories.append({
                "observations": states[i],
                "actions": actions[i],
                "rewards": rewards[i],
                "dones": dones_list[i],
            })
        logger.info(f"CSV parsed: {len(self.trajectories)} trajectories")

    def _save_cache(self, cache_path: str):
        """Atomically publish a complete cache with source metadata."""
        cache = {
            "cache_version": self._CACHE_VERSION,
            "source_signature": self._cache_source_signature,
            "trajectories": self.trajectories,
            "traj_lens": self.traj_lens,
            "returns": self.returns,
            "state_mean": self.state_mean,
            "state_std": self.state_std,
        }
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=os.path.dirname(os.path.abspath(cache_path)),
                prefix=".traj_cache_", suffix=".tmp", delete=False,
            ) as f:
                temp_path = f.name
                pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temp_path, cache_path)
            logger.info(f"Saved trajectory cache: {cache_path}")
        except Exception as exc:
            logger.warning(f"Failed to save trajectory cache: {exc}")
        finally:
            if temp_path is not None and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except OSError as exc:
                    logger.warning("Failed to remove temporary trajectory cache: %s", exc)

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
        timesteps[timesteps >= self.max_ep_len] = self.max_ep_len - 1

        rtg = self._discount_cumsum(traj["rewards"][start_t:], gamma=1.0)[
            : s.shape[0] + 1
        ].reshape(-1, 1)
        if rtg.shape[0] <= s.shape[0]:
            rtg = np.concatenate([rtg, np.zeros((1, 1))], axis=0)

        tlen = s.shape[0]
        s = np.concatenate(
            [np.zeros((self.K - tlen, self.state_dim)), s], axis=0
        )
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
        timesteps = np.concatenate(
            [np.zeros((self.K - tlen)), timesteps], axis=0
        )
        mask = np.concatenate(
            [np.zeros((self.K - tlen)), np.ones(tlen)], axis=0
        )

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


# ============================================================================
# Blueprint-based Training
# ============================================================================

def train_from_blueprint(
    blueprint_path: str,
    save_dir: str,
    data_path: Optional[str] = None,
    extra_lib_dirs: Optional[List[str]] = None,
    seed: int = 1,
    device: Optional[str] = None,
    training_config: Optional[Dict[str, Any]] = None,
    env_constants: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, str, Dict[str, Any]]:
    """Train a model defined by a blueprint.

    Args:
        blueprint_path: Path to the blueprint file (JSON or YAML).
        save_dir: Directory to save checkpoints and normalization stats.
        data_path: Training CSV path. Defaults to
            auctionnet_env/data/trajectory/trajectory_data_all.csv, with
            AUCTIONNET_ROOT optionally overriding auctionnet_env.
        extra_lib_dirs: Additional directories for generated modules.
        seed: Random seed.
        device: PyTorch device string.
        training_config: Training parameters from evolve_config.
            Overrides any procedures in the blueprint.
        env_constants: Environment-specific defaults (scale, target_return,
            state_dim, etc.) used when absent from the blueprint constants.
            These are NOT written into the blueprint file itself.

    Returns:
        Tuple of (model, save_dir, training_stats).
    """
    from executor import GraphExecutor, Blueprint

    set_global_seed(seed)

    # Parse blueprint
    bp = Blueprint.from_yaml(blueprint_path)
    constants = bp.constants

    # Fill absent constants from env_constants without modifying the file.
    ecfg = env_constants or {}
    for key, value in ecfg.items():
        if key not in constants:
            constants[key] = value

    # Resolve data path
    if data_path is None:
        data_path = DEFAULT_TRAIN_DATA_PATH

    # Training parameters: use training_config (from evolve_config),
    # fall back to blueprint procedures for backward compatibility.
    tcfg = training_config or {}
    procedures = bp.procedures or {}
    train_cfg = procedures.get("training", {})
    data_cfg_bp = train_cfg.get("data", {})
    opt_cfg_bp = procedures.get("optimizer", {}).get("main_opt", {})
    data_cfg_ext = tcfg.get("data", {})

    state_dim = constants.get("state_dim", 16)
    act_dim = constants.get("act_dim", 1)
    K = constants.get("context_length", 20)
    max_ep_len = constants.get("max_ep_len", 48)
    scale = constants.get("scale", 100)
    target_return = constants.get("target_return", 1.0)
    scale_action = constants.get("scale_action", True)

    batch_size = tcfg.get("batch_size", train_cfg.get("batch_size", 64))
    num_steps = tcfg.get("num_steps", train_cfg.get("num_steps", 2000))
    save_interval = tcfg.get("save_interval", train_cfg.get("save_interval", 2000))
    loss_fn_name = train_cfg.get("loss_function", tcfg.get("loss_function", "mse"))
    grad_clip = tcfg.get("grad_clip_norm", train_cfg.get("grad_clip_norm", 0.25))
    lr = tcfg.get("lr", opt_cfg_bp.get("lr", 0.0001))
    weight_decay = tcfg.get("weight_decay", opt_cfg_bp.get("weight_decay", 0.0001))
    weighting = data_cfg_ext.get("weighting", data_cfg_bp.get("weighting", "RW"))
    alpha = data_cfg_ext.get("alpha", data_cfg_bp.get("alpha", 0.1))


    # Build replay buffer
    replay_buffer = EpisodeReplayBuffer(
        state_dim=state_dim,
        act_dim=act_dim,
        data_path=data_path,
        max_ep_len=max_ep_len,
        scale=scale,
        K=K,
        weighting_standard=weighting,
        alpha=alpha,
        scale_action=scale_action,
    )
    logger.info(f"Replay buffer: {len(replay_buffer.trajectories)} trajectories")

    # Build model from blueprint
    executor = GraphExecutor(
        blueprint=bp,
        extra_lib_dirs=extra_lib_dirs,
        device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")),
    )

    from executor.graph_executor import (
        DTModelFromBlueprint, GraphTrainingStep,
    )

    model = DTModelFromBlueprint(
        executor=executor,
        state_mean=replay_buffer.state_mean,
        state_std=replay_buffer.state_std,
        max_length=K,
        max_ep_len=max_ep_len,
        scale=scale,
        target_return=target_return,
        act_dim=act_dim,
        state_dim=state_dim,
    )

    # Check if blueprint defines a custom training step
    custom_training_step = None
    step_cfg = train_cfg.get("training_step", {})
    if step_cfg.get("class_path"):
        custom_training_step = GraphTrainingStep(
            executor=executor,
            blueprint=bp,
            extra_lib_dirs=extra_lib_dirs,
            device=executor.device,
        )
        logger.info(
            f"Using custom training step: {step_cfg['class_path']}"
        )

    # Setup save directory
    os.makedirs(save_dir, exist_ok=True)

    # Save config and normalization stats
    config = {
        "blueprint": blueprint_path,
        "state_dim": state_dim,
        "act_dim": act_dim,
        "K": K,
        "max_ep_len": max_ep_len,
        "scale": scale,
        "target_return": target_return,
        "seed": seed,
        "constants": constants,
    }
    config["state_mean"] = replay_buffer.state_mean.tolist()
    config["state_std"] = replay_buffer.state_std.tolist()

    def _json_default(obj):
        """Fallback serializer: convert ConstTag and other non-serializable
        objects to their string representation so param.json never fails."""
        from executor.graph_executor import ConstTag as _ConstTag
        if isinstance(obj, _ConstTag):
            return f"!const {obj.name}"
        return str(obj)

    with open(os.path.join(save_dir, "param.json"), "w") as f:
        json.dump(config, f, indent=2, default=_json_default)
    with open(os.path.join(save_dir, "normalize_dict.pkl"), "wb") as f:
        pickle.dump({
            "state_mean": replay_buffer.state_mean,
            "state_std": replay_buffer.state_std,
        }, f)

    # ---- Multi-stage vs single-stage training ----
    training_stages = bp.training_stages

    if training_stages:
        # Multi-stage training (e.g., AIGB: planner → invdyn)
        warmup_steps = tcfg.get("warmup_steps", procedures.get("optimizer", {}).get("main_opt", {}).get("warmup_steps", 10000))
        training_stats = _run_multi_stage_training(
            executor=executor,
            model=model,
            replay_buffer=replay_buffer,
            training_stages=training_stages,
            save_dir=save_dir,
            seed=seed,
            num_steps=num_steps,
            default_batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            warmup_steps=warmup_steps,
            grad_clip=grad_clip,
            save_interval=save_interval,
            tcfg=tcfg,
        )
    else:
        # Single-stage training (default: DT, IQL, etc.)
        training_stats = _run_single_stage_training(
            executor=executor,
            model=model,
            custom_training_step=custom_training_step,
            replay_buffer=replay_buffer,
            save_dir=save_dir,
            seed=seed,
            num_steps=num_steps,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            save_interval=save_interval,
            loss_fn_name=loss_fn_name,
            tcfg=tcfg,
            procedures=procedures,
            K=K,
            scale=scale,
        )

    return model, save_dir, training_stats


def _run_single_stage_training(
    executor, model, custom_training_step, replay_buffer,
    save_dir, seed, num_steps, batch_size, lr, weight_decay,
    grad_clip, save_interval, loss_fn_name, tcfg, procedures, K, scale,
):
    """Original single-stage training loop (DT, IQL, etc.)."""
    all_params = (
        custom_training_step.get_parameters()
        if custom_training_step is not None
        else executor.get_parameters()
    )
    optimizer = torch.optim.AdamW(
        all_params, lr=lr, weight_decay=weight_decay
    )
    warmup_steps = tcfg.get(
        "warmup_steps",
        procedures.get("scheduler", {}).get("warmup", {}).get(
            "warmup_steps", 10000
        ),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda steps: min((steps + 1) / warmup_steps, 1)
    )

    sampler = WeightedRandomSampler(
        replay_buffer.p_sample,
        num_samples=num_steps * batch_size,
        replacement=True,
    )
    dataloader = DataLoader(replay_buffer, sampler=sampler, batch_size=batch_size)

    executor.train()
    logger.info(
        f"Starting training: {num_steps} steps, K={K}, scale={scale}, "
        f"loss={loss_fn_name}"
    )

    training_stats = {"losses": []}

    _divergence_guard = tcfg.get("enable_divergence_early_stop", False)
    _consecutive_nan = 0
    _nan_stop_threshold = 10
    _consecutive_neg = 0
    _neg_stop_threshold = 50
    _early_stopped = False
    _early_stop_reason = ""

    _loss_component_history: Dict[str, List[float]] = {}
    _gradient_norms: Dict[str, List[float]] = {}
    _diag_interval = 200

    for i, (states, actions, rewards, dones, rtg, timesteps, attention_mask) in enumerate(dataloader):
        train_loss, loss_components = model.step(
            states, actions, rewards, dones, rtg, timesteps,
            attention_mask, optimizer, grad_clip=grad_clip,
        )
        scheduler.step()

        training_stats["losses"].append(train_loss)

        # --- Divergence detection (controlled by config) ---
        if _divergence_guard:
            if _math.isnan(train_loss) or _math.isinf(train_loss):
                _consecutive_nan += 1
                _consecutive_neg = 0
                if _consecutive_nan >= _nan_stop_threshold:
                    logger.warning(
                        "NaN/Inf loss for %d consecutive steps at step %d. "
                        "Stopping training early.",
                        _consecutive_nan, i + 1,
                    )
                    _early_stopped = True
                    _early_stop_reason = "nan_divergence"
                    break
            elif train_loss < 0:
                _consecutive_nan = 0
                _consecutive_neg += 1
                if _consecutive_neg >= _neg_stop_threshold:
                    logger.warning(
                        "Negative loss for %d consecutive steps at step %d "
                        "(loss=%.4f). Likely a runaway learnable Scale or "
                        "unbounded loss component. Stopping training early.",
                        _consecutive_neg, i + 1, train_loss,
                    )
                    _early_stopped = True
                    _early_stop_reason = "negative_loss_divergence"
                    break
            else:
                _consecutive_nan = 0
                _consecutive_neg = 0

        if (i + 1) % _diag_interval == 0:
            logger.info(f"Step: {i + 1} Loss: {train_loss:.6f}")
            for comp_name, comp_val in loss_components.items():
                _loss_component_history.setdefault(comp_name, []).append(comp_val)
            for node_name, mod in executor.modules.items():
                grad_norm = 0.0
                n_params = 0
                for p in mod.parameters():
                    if p.grad is not None:
                        grad_norm += p.grad.data.norm(2).item() ** 2
                        n_params += 1
                if n_params > 0:
                    grad_norm = grad_norm ** 0.5
                    _gradient_norms.setdefault(node_name, []).append(grad_norm)

        if (i + 1) % save_interval == 0:
            ckpt_name = f"dt_blueprint_seed_{seed}_step_{i + 1}.pt"
            ckpt_path = os.path.join(save_dir, ckpt_name)
            if custom_training_step is not None:
                custom_training_step.save(ckpt_path)
            else:
                executor.save(ckpt_path)

    final_name = f"dt_blueprint_seed_{seed}_step_{num_steps}.pt"
    final_path = os.path.join(save_dir, final_name)
    if custom_training_step is not None:
        custom_training_step.save(final_path)
    else:
        executor.save(final_path)

    if _early_stopped:
        training_stats["early_stopped"] = True
        training_stats["early_stopped_reason"] = _early_stop_reason
        training_stats["early_stopped_at_step"] = i + 1
        logger.info(
            "Training early-stopped at step %d due to %s. "
            "Model saved to %s", i + 1, _early_stop_reason, save_dir,
        )
    else:
        logger.info(f"Training complete. Model saved to {save_dir}")

    losses = training_stats["losses"]
    if losses:
        training_stats["loss_start"] = losses[0]
        training_stats["loss_end"] = losses[-1]
        training_stats["loss_min"] = min(losses)
        if losses[0] > 0:
            training_stats["loss_reduction_pct"] = round(
                (1 - losses[-1] / losses[0]) * 100, 1
            )

    if _loss_component_history:
        loss_diag = {}
        for comp_name, values in _loss_component_history.items():
            loss_diag[comp_name] = {
                "start": round(values[0], 6),
                "end": round(values[-1], 6),
                "min": round(min(values), 6),
                "trend": (
                    "decreasing" if values[-1] < values[0] * 0.9
                    else "increasing" if values[-1] > values[0] * 1.1
                    else "flat"
                ),
            }
        training_stats["loss_diagnostics"] = loss_diag

    if _gradient_norms:
        grad_diag = {}
        for node_name, norms in _gradient_norms.items():
            grad_diag[node_name] = {
                "mean_norm": round(sum(norms) / len(norms), 6),
                "max_norm": round(max(norms), 6),
            }
        training_stats["gradient_diagnostics"] = grad_diag

    return training_stats


def _run_multi_stage_training(
    executor, model, replay_buffer, training_stages,
    save_dir, seed, num_steps, default_batch_size,
    lr, weight_decay, warmup_steps, grad_clip, save_interval,
    tcfg=None,
):
    """Multi-stage training loop for algorithms like AIGB.

    Each stage trains only a subset of graph nodes with its own optimizer,
    loss node, and checkpoint. Total steps are split evenly across stages.
    Each stage uses a warmup LR scheduler consistent with single-stage training.
    """
    training_stats = {"stages": {}}

    # Split total training steps evenly across all stages
    num_steps_per_stage = max(1, num_steps // len(training_stages))

    for stage_idx, stage in enumerate(training_stages):
        stage_name = stage.name
        loss_node = stage.loss_node
        trainable_nodes = stage.trainable_nodes
        checkpoint_prefix = stage.checkpoint_prefix or stage_name

        logger.info(
            f"Stage {stage_idx + 1}/{len(training_stages)}: '{stage_name}' "
            f"(trainable={trainable_nodes}, loss={loss_node})"
        )

        stage_params = executor.get_node_parameters(trainable_nodes)
        if not stage_params:
            # If the specified trainable_nodes have no learnable parameters
            # (e.g. all Identity/functional nodes), fall back to training all
            # graph parameters so the optimizer never receives an empty list.
            logger.warning(
                f"Stage '{stage_name}': trainable_nodes {trainable_nodes} "
                f"have no learnable parameters. Falling back to all graph "
                f"parameters to avoid empty optimizer error."
            )
            stage_params = executor.get_parameters()
        stage_optimizer = torch.optim.AdamW(
            stage_params, lr=lr, weight_decay=weight_decay
        )
        stage_scheduler = torch.optim.lr_scheduler.LambdaLR(
            stage_optimizer,
            lambda steps: min((steps + 1) / warmup_steps, 1),
        )

        stage_steps = num_steps_per_stage
        sampler = WeightedRandomSampler(
            replay_buffer.p_sample,
            num_samples=stage_steps * default_batch_size,
            replacement=True,
        )
        dataloader = DataLoader(
            replay_buffer, sampler=sampler, batch_size=default_batch_size
        )

        executor.train()
        stage_losses = []

        _divergence_guard = (tcfg or {}).get("enable_divergence_early_stop", False)
        _consecutive_nan = 0
        _nan_stop_threshold = 10
        _consecutive_neg = 0
        _neg_stop_threshold = 50
        _stage_early_stopped = False
        _stage_stop_reason = ""
        _stage_loss_components: Dict[str, List[float]] = {}
        _stage_grad_norms: Dict[str, List[float]] = {}
        _diag_interval = 200

        for i, (states, actions, rewards, dones, rtg, timesteps, attention_mask) in enumerate(dataloader):
            states = states.to(executor.device)
            actions = actions.to(executor.device)
            rewards = rewards.to(executor.device)
            dones = dones.to(executor.device)
            rtg = rtg.to(executor.device)
            timesteps = timesteps.to(executor.device)
            attention_mask = attention_mask.to(executor.device)

            graph_inputs = {
                "states": states,
                "actions": actions,
                "rewards": rewards,
                "dones": dones,
                "returns_to_go": rtg[:, :-1],
                "timesteps": timesteps,
                "attention_mask": attention_mask,
            }
            outputs = executor.execute_graph(graph_inputs)

            loss = outputs.get(loss_node)
            if loss is None:
                # Fuzzy fallback: find any scalar tensor whose name contains
                # the loss_node string, or any name containing "loss".
                # This handles cases where the LLM renames the loss node
                # (e.g. "combined_loss", "total_loss") but forgets to update
                # the training_stages loss_node field.
                loss_candidates = [
                    name for name in outputs
                    if (loss_node.lower() in name.lower() or "loss" in name.lower())
                    and isinstance(outputs[name], torch.Tensor)
                    and outputs[name].numel() <= 1
                ]
                if loss_candidates:
                    fallback_name = loss_candidates[-1]
                    logger.warning(
                        f"Stage '{stage_name}': loss_node '{loss_node}' not found; "
                        f"using '{fallback_name}' as fallback. "
                        f"Available: {list(outputs.keys())}"
                    )
                    loss = outputs[fallback_name]
                else:
                    raise ValueError(
                        f"Stage '{stage_name}' loss_node '{loss_node}' "
                        f"not found in graph outputs. "
                        f"Available: {list(outputs.keys())}"
                    )
            if loss.numel() != 1:
                loss = loss.mean()

            stage_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(stage_params, grad_clip)
            stage_optimizer.step()
            stage_scheduler.step()

            # Post-step hook: soft-update target networks for IQL-style
            # modules.  IQLLoss._soft_update_targets() uses @torch.no_grad
            # so this is safe to call after backward().
            for _mod in executor.modules.values():
                if hasattr(_mod, "_soft_update_targets") and _mod.training:
                    _mod._soft_update_targets()

            loss_val = loss.detach().cpu().item()
            stage_losses.append(loss_val)

            # --- Divergence detection (controlled by config) ---
            if _divergence_guard:
                if _math.isnan(loss_val) or _math.isinf(loss_val):
                    _consecutive_nan += 1
                    _consecutive_neg = 0
                    if _consecutive_nan >= _nan_stop_threshold:
                        logger.warning(
                            "Stage '%s': NaN/Inf loss for %d consecutive "
                            "steps at step %d. Stopping stage early.",
                            stage_name, _consecutive_nan, i + 1,
                        )
                        _stage_early_stopped = True
                        _stage_stop_reason = "nan_divergence"
                        break
                elif loss_val < 0:
                    _consecutive_nan = 0
                    _consecutive_neg += 1
                    if _consecutive_neg >= _neg_stop_threshold:
                        logger.warning(
                            "Stage '%s': negative loss for %d consecutive "
                            "steps at step %d (loss=%.4f). Likely a runaway "
                            "learnable Scale. Stopping stage early.",
                            stage_name, _consecutive_neg, i + 1, loss_val,
                        )
                        _stage_early_stopped = True
                        _stage_stop_reason = "negative_loss_divergence"
                        break
                else:
                    _consecutive_nan = 0
                    _consecutive_neg = 0

            if (i + 1) % 200 == 0:
                logger.info(
                    f"[{stage_name}] Step {i + 1}: loss={loss_val:.6f}"
                )
                for out_name, out_val in outputs.items():
                    if (isinstance(out_val, torch.Tensor)
                            and out_val.numel() <= 1):
                        try:
                            _stage_loss_components.setdefault(
                                out_name, []
                            ).append(out_val.detach().cpu().item())
                        except Exception:
                            pass
                for tn in trainable_nodes:
                    mod = executor.modules.get(tn)
                    if mod is None:
                        continue
                    gn = 0.0
                    np_ = 0
                    for p in mod.parameters():
                        if p.grad is not None:
                            gn += p.grad.data.norm(2).item() ** 2
                            np_ += 1
                    if np_ > 0:
                        _stage_grad_norms.setdefault(
                            tn, []
                        ).append(gn ** 0.5)

            if (i + 1) % save_interval == 0:
                ckpt_name = f"{checkpoint_prefix}_seed_{seed}_step_{i + 1}.pt"
                executor.save_nodes(
                    os.path.join(save_dir, ckpt_name), trainable_nodes
                )

        # Final save for this stage
        final_name = f"{checkpoint_prefix}_seed_{seed}_step_{stage_steps}.pt"
        executor.save_nodes(
            os.path.join(save_dir, final_name), trainable_nodes
        )

        if _stage_early_stopped:
            logger.info(
                "Stage '%s' early-stopped at step %d due to %s. "
                "Checkpoint: %s",
                stage_name, i + 1, _stage_stop_reason, final_name,
            )
        else:
            logger.info(
                f"Stage '{stage_name}' complete. "
                f"Checkpoint: {final_name}"
            )

        stage_info = {
            "losses": stage_losses,
            "loss_start": stage_losses[0] if stage_losses else 0,
            "loss_end": stage_losses[-1] if stage_losses else 0,
            "loss_min": min(stage_losses) if stage_losses else 0,
            "early_stopped": _stage_early_stopped,
            "early_stopped_reason": _stage_stop_reason,
        }
        if _stage_loss_components:
            ld = {}
            for cn, vals in _stage_loss_components.items():
                ld[cn] = {
                    "start": round(vals[0], 6),
                    "end": round(vals[-1], 6),
                    "min": round(min(vals), 6),
                    "trend": (
                        "decreasing" if vals[-1] < vals[0] * 0.9
                        else "increasing" if vals[-1] > vals[0] * 1.1
                        else "flat"
                    ),
                }
            stage_info["loss_diagnostics"] = ld
        if _stage_grad_norms:
            gd = {}
            for nn_, norms in _stage_grad_norms.items():
                gd[nn_] = {
                    "mean_norm": round(sum(norms) / len(norms), 6),
                    "max_norm": round(max(norms), 6),
                }
            stage_info["gradient_diagnostics"] = gd
        training_stats["stages"][stage_name] = stage_info

    # Also save a combined checkpoint with all nodes
    combined_name = f"combined_seed_{seed}.pt"
    executor.save(os.path.join(save_dir, combined_name))
    logger.info(f"Multi-stage training complete. All saved to {save_dir}")

    # Flatten losses for backward-compatible stats
    all_losses = []
    for stage_data in training_stats["stages"].values():
        all_losses.extend(stage_data["losses"])
    training_stats["losses"] = all_losses
    if all_losses:
        training_stats["loss_start"] = all_losses[0]
        training_stats["loss_end"] = all_losses[-1]
        training_stats["loss_min"] = min(all_losses)
        if all_losses[0] > 0:
            training_stats["loss_reduction_pct"] = round(
                (1 - all_losses[-1] / all_losses[0]) * 100, 1
            )
    return training_stats


# ============================================================================
# Shape Annotation Validation
# ============================================================================

def _check_shape_annotations(
    bp,
    outputs: Dict[str, Any],
    batch_size: int,
    seq_len: int,
) -> List[str]:
    """Compare declared expected_output shapes against actual forward-pass shapes.

    Returns a list of warning strings for mismatches. Advisory only — never
    causes preflight failure.
    """
    import re

    warnings = []
    constants = bp.constants

    for node_name, node_spec in bp.nodes.items():
        expected = node_spec.expected_output
        if not expected:
            continue

        tensor = outputs.get(node_name)
        if tensor is None or not isinstance(tensor, torch.Tensor):
            continue

        if expected.strip().lower() == "scalar":
            if tensor.numel() != 1:
                warnings.append(
                    f"{node_name}: expected scalar, got shape {list(tensor.shape)}"
                )
            continue

        match = re.match(r"\((.+)\)", expected.strip())
        if not match:
            continue

        dim_strs = [d.strip() for d in match.group(1).split(",")]
        resolved_dims = []
        resolvable = True
        for dim_str in dim_strs:
            if dim_str == "B":
                resolved_dims.append(batch_size)
            elif dim_str == "T":
                resolved_dims.append(seq_len)
            elif "*" in dim_str:
                parts = dim_str.split("*")
                try:
                    val = 1
                    for p in parts:
                        p = p.strip()
                        if p == "B":
                            val *= batch_size
                        elif p == "T":
                            val *= seq_len
                        elif p in constants:
                            val *= int(constants[p])
                        else:
                            val *= int(p)
                    resolved_dims.append(val)
                except (ValueError, KeyError):
                    resolvable = False
                    break
            elif dim_str in constants:
                resolved_dims.append(int(constants[dim_str]))
            else:
                try:
                    resolved_dims.append(int(dim_str))
                except ValueError:
                    resolvable = False
                    break

        if not resolvable:
            continue

        expected_shape = tuple(resolved_dims)
        if tuple(tensor.shape) != expected_shape:
            warnings.append(
                f"{node_name}: declared {expected} -> {expected_shape}, "
                f"actual {list(tensor.shape)}"
            )

    return warnings


# ============================================================================
# Preflight Checks
# ============================================================================

def run_preflight_check(
    blueprint_path: str,
    extra_lib_dirs: Optional[List[str]] = None,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Run preflight checks on a blueprint.

    Validates:
    1. Blueprint parsing (JSON or YAML)
    2. Module loading (all class_paths resolve)
    3. Graph construction
    4. Forward pass with dummy data  ← also captures node data schema
    5. Save/load roundtrip

    Args:
        blueprint_path: Path to blueprint file (JSON or YAML).
        extra_lib_dirs: Additional directories for generated modules.

    Returns:
        Tuple of (success, message, node_data_schema).
        ``node_data_schema`` maps each node name to its output tensor shape
        list (e.g. ``[2, 10, 64]``).  ``None`` when the forward pass was
        never reached.
    """
    import tempfile
    from executor import GraphExecutor, Blueprint

    checks_passed = []
    node_data_schema: Optional[Dict[str, Any]] = None

    # Check 1: Blueprint parsing (JSON or YAML)
    try:
        bp = Blueprint.from_yaml(blueprint_path)
        checks_passed.append("blueprint_parse")
    except Exception as e:
        return False, f"Blueprint parsing failed: {e}", None

    constants = bp.constants
    state_dim = constants.get("state_dim", 16)
    act_dim = constants.get("act_dim", 1)
    embed_dim = constants.get("embed_dim", 64)

    # Check 2: Module loading & graph construction
    try:
        executor = GraphExecutor(
            blueprint=bp,
            extra_lib_dirs=extra_lib_dirs,
            device=torch.device("cpu"),
        )
        checks_passed.append("graph_construction")
    except Exception as e:
        return False, f"Graph construction failed: {e}", None

    # Check 3: Forward pass
    try:
        max_ep_len = constants.get("max_ep_len", 48)

        # DT-paradigm base inputs (states, actions, RTG, etc.)
        batch_size, seq_len = 2, 10
        attention_mask = torch.ones(batch_size, seq_len)
        # Pre-expand attention_mask for custom operators replacing
        # TransformerCore that need (B, 3T) mask directly.
        num_streams = 3
        expanded_attention_mask = (
            attention_mask.unsqueeze(-1)
            .expand(-1, -1, num_streams)
            .reshape(batch_size, seq_len * num_streams)
        )
        test_inputs = {
            "states": torch.randn(batch_size, seq_len, state_dim),
            "actions": torch.randn(batch_size, seq_len, act_dim),
            "returns_to_go": torch.randn(batch_size, seq_len, 1),
            "timesteps": torch.randint(0, max_ep_len, (batch_size, seq_len)),
            "attention_mask": attention_mask,
            "expanded_attention_mask": expanded_attention_mask,
        }

        # Dynamically add any extra train inputs declared by the blueprint
        # (e.g. "rewards", "dones") so that nodes referencing them don't
        # fail with "input not available" during the forward pass.
        declared_inputs = set(getattr(bp, "train_inputs", []))
        extra_input_shapes = {
            "rewards": (batch_size, seq_len, 1),
            "dones": (batch_size, seq_len),
        }
        for input_name in declared_inputs:
            if input_name not in test_inputs:
                shape = extra_input_shapes.get(
                    input_name, (batch_size, seq_len, 1)
                )
                test_inputs[input_name] = (
                    torch.randint(0, 2, shape) if input_name == "dones"
                    else torch.randn(*shape)
                )
        executor.eval()

        # Forward pass with timeout protection — LLM-generated operators
        # may contain infinite loops (e.g. `while tensor.dim() > N:
        # tensor = tensor.squeeze(-1)` when squeeze is a no-op).
        import signal
        import threading

        class _PreflightTimeout(Exception):
            pass

        _PREFLIGHT_TIMEOUT_S = 30  # seconds

        # SIGALRM only works in the main thread; fall back to no timeout
        # if called from a worker thread (shouldn't happen in practice).
        _use_alarm = threading.current_thread() is threading.main_thread()

        if _use_alarm:
            def _timeout_handler(signum, frame):
                raise _PreflightTimeout(
                    "Forward pass timed out (likely infinite loop in "
                    "a generated operator)"
                )

            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(_PREFLIGHT_TIMEOUT_S)

        try:
            with torch.no_grad():
                outputs = executor.execute_graph(test_inputs)
        except _PreflightTimeout as e:
            return False, f"Forward pass failed: {e}", None
        finally:
            if _use_alarm:
                signal.alarm(0)  # cancel alarm
                signal.signal(signal.SIGALRM, old_handler)

        # Capture node data schema (tensor shapes from the forward pass)
        node_data_schema = {}
        for name, tensor in outputs.items():
            if isinstance(tensor, torch.Tensor):
                entry = {
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                }
                node_spec = bp.nodes.get(name)
                if node_spec and node_spec.expected_output:
                    entry["expected_output"] = node_spec.expected_output
                node_data_schema[name] = entry

        # Check declared expected_output shapes against actual shapes
        shape_warnings = _check_shape_annotations(
            bp, outputs, batch_size, seq_len,
        )
        if shape_warnings:
            for w in shape_warnings:
                logger.warning("Shape annotation mismatch: %s", w)
            node_data_schema["_shape_warnings"] = shape_warnings

        # Verify the main prediction node's output shape
        pred_actions = outputs.get("predicted_actions")
        if pred_actions is None:
            return False, "No 'predicted_actions' node output found", node_data_schema
        expected_shape = (batch_size, seq_len, act_dim)
        if pred_actions.shape != expected_shape:
            return False, (
                f"predicted_actions shape {pred_actions.shape} != "
                f"expected {expected_shape}"
            ), node_data_schema
        checks_passed.append("forward_pass")

        # Check 3b: Verify loss node exists and produces a scalar tensor.
        # Two failure modes caught here:
        # 1. LLM defines loss modules (e.g. IQLLoss) but doesn't wire them
        #    into training_stages.loss_node → training silently ignores them
        # 2. Loss node returns per-batch (B,) tensor → crash in backward()
        loss_node_name = None
        stages = getattr(bp, "training_stages", [])
        if stages:
            loss_node_name = getattr(stages[0], "loss_node", None)
        if not loss_node_name:
            for candidate in ("loss", "total_loss", "combined_loss", "main_loss"):
                if candidate in outputs:
                    loss_node_name = candidate
                    break

        # Validate: training_stages.loss_node must exist in graph outputs
        if stages and loss_node_name:
            if loss_node_name not in outputs:
                # Check fuzzy match (training loop also does this)
                fuzzy_candidates = [
                    name for name in outputs
                    if (loss_node_name.lower() in name.lower()
                        or "loss" in name.lower())
                    and isinstance(outputs[name], torch.Tensor)
                    and outputs[name].numel() <= 1
                ]
                if not fuzzy_candidates:
                    return False, (
                        f"Training stage loss_node '{loss_node_name}' is not "
                        f"in graph outputs. The graph executed successfully but "
                        f"the loss node was not reached. This usually means the "
                        f"loss module exists but is not wired into the graph's "
                        f"computation flow. Available outputs: "
                        f"{sorted(outputs.keys())}"
                    ), node_data_schema
                else:
                    logger.warning(
                        "loss_node '%s' not found directly; fuzzy matches: %s",
                        loss_node_name, fuzzy_candidates,
                    )
                    loss_node_name = fuzzy_candidates[-1]

        if loss_node_name and loss_node_name in outputs:
            loss_tensor = outputs[loss_node_name]
            if isinstance(loss_tensor, torch.Tensor) and loss_tensor.dim() > 0:
                logger.warning(
                    f"Loss node '{loss_node_name}' returned non-scalar tensor "
                    f"shape {list(loss_tensor.shape)}. Training will auto-reduce "
                    f"via .mean(), but loss modules should ideally return a scalar."
                )

        # Warn about orphaned loss-like modules not in the loss chain.
        # This catches the pattern where LLM creates IQLLoss but doesn't
        # wire it into training_stages, leading to score=0-no-error.
        if loss_node_name and hasattr(bp, "nodes") and bp.nodes:
            loss_class_names = {"IQLLoss", "MaskedMSELoss", "MSELoss", "Loss"}
            for node_name, node_spec in bp.nodes.items():
                node_class = getattr(node_spec, "class_path", "") or ""
                class_basename = node_class.rsplit(".", 1)[-1] if node_class else ""
                if class_basename in loss_class_names and node_name != loss_node_name:
                    # Check if this loss node appears in outputs (i.e. was executed)
                    if node_name not in outputs:
                        logger.warning(
                            "Orphaned loss module detected: node '%s' (%s) is "
                            "not the training loss_node '%s'. If this module "
                            "should contribute to training, wire it into the "
                            "loss chain. Current loss_node: '%s'.",
                            node_name, class_basename,
                            loss_node_name, loss_node_name,
                        )

        checks_passed.append("loss_scalar_check")

    except Exception as e:
        return False, f"Forward pass failed: {e}", node_data_schema

    # Check 4: Save/load roundtrip
    try:
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
            tmp_path = tmp.name
        executor.save(tmp_path)

        executor2 = GraphExecutor(
            blueprint=bp,
            extra_lib_dirs=extra_lib_dirs,
            device=torch.device("cpu"),
        )
        executor2.load(tmp_path)
        os.remove(tmp_path)
        checks_passed.append("save_load_roundtrip")
    except Exception as e:
        return False, f"Save/load roundtrip failed: {e}", node_data_schema

    # Check 5: DTModelFromBlueprint compatibility
    try:
        from executor.graph_executor import DTModelFromBlueprint

        dummy_mean = np.zeros(state_dim, dtype=np.float32)
        dummy_std = np.ones(state_dim, dtype=np.float32)

        model = DTModelFromBlueprint(
            executor=executor,
            state_mean=dummy_mean,
            state_std=dummy_std,
            max_length=constants.get("context_length", 20),
            max_ep_len=constants.get("max_ep_len", 48),
            scale=constants.get("scale", 100),
            act_dim=act_dim,
            state_dim=state_dim,
        )

        # Test take_actions
        test_state = np.ones(state_dim, dtype=np.float32)
        action1 = model.take_actions(test_state)
        assert isinstance(action1, np.ndarray), (
            f"take_actions should return np.ndarray, got {type(action1)}"
        )
        action2 = model.take_actions(test_state, pre_reward=0.1)
        assert isinstance(action2, np.ndarray)

        # Test init_eval
        model.init_eval()
        action3 = model.take_actions(test_state)
        assert isinstance(action3, np.ndarray)
        checks_passed.append("dt_model_compat")
    except Exception as e:
        return False, f"DTModelFromBlueprint compat check failed: {e}", node_data_schema

    # Check 6: Validate training_stages.trainable_nodes reference existing graph nodes
    # This catches the common LLM mistake of listing node names in trainable_nodes
    # that don't exist in the graph (e.g. "film_gate" instead of "budget_film_gate").
    if bp.training_stages:
        graph_node_names = set(executor.modules.keys())
        for stage in bp.training_stages:
            missing = [n for n in stage.trainable_nodes if n not in graph_node_names]
            if missing:
                return False, (
                    f"Training stage '{stage.name}' references nodes not in graph: "
                    f"{missing}. Available nodes: {sorted(graph_node_names)}"
                ), node_data_schema
        checks_passed.append("trainable_nodes_valid")

    summary = (
        f"All {len(checks_passed)} preflight checks passed: "
        f"{', '.join(checks_passed)}"
    )
    return True, summary, node_data_schema


# ============================================================================
# Shell-based Evaluation (for AuctionNet and similar tasks)
# ============================================================================

def _run_shell_evaluation(
    eval_config: Dict[str, Any],
    checkpoint_path: str,
    blueprint_path: str,
) -> Dict[str, Any]:
    """Run evaluation via an external shell command.

    Used by tasks like AuctionNet that have their own evaluation scripts
    (e.g. eval_single_evolve.sh) instead of the AuctionNet environment.

    The shell command template in ``eval_config["shell_cmd"]`` supports
    ``{checkpoint}``, ``{blueprint}``, and ``{eval_data}`` as unquoted
    placeholders. The runner quotes the corresponding paths. The function
    auto-detects free GPUs and appends ``--devices`` if the template
    does not already include one.

    Returns a metrics dict with ``combined_score`` and optional
    ``per_budget_gmv`` parsed from the script output.
    """
    import shlex
    import subprocess as _subprocess

    shell_cmd_template = eval_config.get("shell_cmd", "")
    if not shell_cmd_template:
        return {
            "combined_score": 0.0,
            "error": "eval.mode is 'shell' but no shell_cmd configured",
            "per_budget_gmv": {},
        }

    work_dir = eval_config.get("work_dir", os.getcwd())
    timeout_minutes = eval_config.get("timeout_minutes", 30)

    # Auto-detect free GPUs for --devices flag
    devices_str = ""
    try:
        nv_result = _subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=10,
        )
        if nv_result.returncode == 0:
            free_gpus = []
            for line in nv_result.stdout.strip().splitlines():
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    idx = int(parts[0].strip())
                    free_mem = int(parts[1].strip())
                    util_pct = int(parts[2].strip())
                    # Only select GPUs that are both memory-rich AND idle
                    if free_mem >= 4000 and util_pct < 80:
                        free_gpus.append(f"cuda:{idx}")
            # No hard cap — let the eval script decide how to distribute
            devices_str = " ".join(free_gpus)
    except Exception:
        devices_str = ""

    # Build the command
    cmd = shell_cmd_template.format(
        checkpoint=shlex.quote(checkpoint_path or ""),
        blueprint=shlex.quote(blueprint_path),
        eval_data=shlex.quote(eval_config.get("data_path") or ""),
    )

    # Append --devices if the template didn't include one and we found GPUs
    if "--devices" not in cmd and devices_str:
        cmd += f' --devices "{devices_str}"'
        logger.info(f"Auto-detected free GPUs: {devices_str}")

    logger.info(f"Running shell evaluation: cd {work_dir} && {cmd}")

    # The script runs in a child shell whose PATH does not necessarily contain
    # the interpreter driving this framework (e.g. when launched through an
    # absolute venv path without activating it).  Pin it so the evaluation
    # imports the very same torch/numpy that training used.
    env = os.environ.copy()
    env.setdefault("PYTHON", sys.executable)

    try:
        result = _subprocess.run(
            cmd,
            shell=True,
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=timeout_minutes * 60,
            env=env,
        )
        output = result.stdout + "\n" + result.stderr

        # Parse combined score from output.
        # Supports both formats:
        #   "Combined Score(β=2): <value>"  (legacy, higher is better)
        #   "Combined MAE: <value>"         (new MAE format, lower is better)
        combined_score = 0.0
        import re as _re
        score_match = _re.search(
            r"Combined\s+(?:Score\(β=2\)|MAE):\s*([\d.]+)", output
        )
        if score_match:
            combined_score = float(score_match.group(1))

        # Parse per-item scores from output lines.
        # If the output contains an "Evaluation Results" marker, only
        # parse lines within that section (avoids matching unrelated
        # numeric output from training scripts).
        # Otherwise fall back to scanning all lines (legacy compatibility).
        per_budget_gmv = {}
        has_results_marker = "Evaluation Results" in output
        in_results_section = not has_results_marker  # if no marker, scan all

        for line in output.splitlines():
            if has_results_marker:
                if "Evaluation Results" in line:
                    in_results_section = True
                    continue
                # Stop at per-subset detail section
                if "Per-subset detail" in line:
                    in_results_section = False
                    continue
            if not in_results_section:
                continue

            # Try 4-column match first (new MAE format)
            rate_match = _re.match(
                r"\s*([\w.+]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$",
                line,
            )
            if not rate_match:
                # Fall back to 5-column match (legacy score format)
                rate_match = _re.match(
                    r"\s*([\w.+]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$",
                    line,
                )
            if rate_match:
                budget_rate = rate_match.group(1)
                per_item_value = rate_match.group(2)
                try:
                    per_budget_gmv[budget_rate] = float(per_item_value)
                except ValueError:
                    pass

        if result.returncode != 0:
            logger.warning(
                f"Shell evaluation exited with code {result.returncode}"
            )
            return {
                "combined_score": 0.0,
                "error": (
                    f"Shell evaluation failed (exit {result.returncode}): "
                    f"{result.stderr[-500:]}"
                ),
                "per_budget_gmv": {},
            }

        # A crashed evaluation still lets the script print a zero-filled table
        # and exit 0.  Reporting that as a legitimate score would feed the
        # evolution loop a fake "this candidate is worthless" signal, so treat
        # an empty parse as the failure it is.
        if combined_score == 0.0 and not per_budget_gmv:
            return {
                "combined_score": 0.0,
                "error": (
                    "Shell evaluation produced no parseable metrics; "
                    f"output tail: {output[-500:]}"
                ),
                "per_budget_gmv": {},
            }

        logger.info(
            f"Shell evaluation complete. "
            f"Combined score: {combined_score:.4f}"
        )
        return {
            "combined_score": combined_score,
            "per_budget_gmv": per_budget_gmv,
        }

    except _subprocess.TimeoutExpired:
        logger.error(
            f"Shell evaluation timed out after {timeout_minutes} minutes"
        )
        return {
            "combined_score": 0.0,
            "error": f"Shell evaluation timed out ({timeout_minutes}min)",
            "per_budget_gmv": {},
        }
    except Exception as exc:
        logger.error(f"Shell evaluation failed: {exc}")
        return {
            "combined_score": 0.0,
            "error": f"Shell evaluation error: {exc}",
            "per_budget_gmv": {},
        }


# ============================================================================
# Subprocess-Isolated Training
# ============================================================================


def _train_subprocess_worker(
    blueprint_path: str,
    save_dir: str,
    data_path: Optional[str],
    extra_lib_dirs: Optional[List[str]],
    seed: int,
    device: Optional[str],
    training_config: Optional[Dict[str, Any]],
    env_constants: Optional[Dict[str, Any]],
    result_path: str,
):
    """Worker function executed in a spawned subprocess for training isolation.

    Runs train_from_blueprint() and writes training_stats to a JSON file.
    This isolates CUDA errors so they cannot corrupt the parent process's
    GPU state.
    """
    try:
        _model, _save_dir, training_stats = train_from_blueprint(
            blueprint_path=blueprint_path,
            save_dir=save_dir,
            data_path=data_path,
            extra_lib_dirs=extra_lib_dirs,
            seed=seed,
            device=device,
            training_config=training_config,
            env_constants=env_constants,
        )
        # Remove non-serializable fields; losses list can be huge
        serializable_stats = {
            k: v for k, v in training_stats.items() if k != "losses"
        }
        serializable_stats["final_loss"] = (
            training_stats["losses"][-1]
            if training_stats.get("losses")
            else None
        )
        serializable_stats["num_loss_entries"] = len(
            training_stats.get("losses", [])
        )
        result = {"success": True, "training_stats": serializable_stats}
    except Exception as exc:
        import traceback
        result = {
            "success": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)


def _resolve_training_device(device: Optional[str]) -> str:
    """Resolve the training device, auto-selecting a free GPU if needed.

    If device is generic "cuda" (no specific GPU index), queries nvidia-smi
    to find the best available GPU based on:
    1. Low GPU utilization (< 30%) — avoids GPUs running heavy compute
    2. High free memory — among idle GPUs, pick the one with most headroom

    If device already specifies an index (e.g., "cuda:2") or is "cpu",
    returns it unchanged.

    Falls back to "cuda:0" if nvidia-smi is unavailable.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Only auto-select when device is exactly "cuda" (no index specified)
    if device != "cuda":
        return device

    try:
        import subprocess as _sp
        result = _sp.run(
            ["nvidia-smi",
             "--query-gpu=index,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return "cuda:0"

        candidates = []
        for line in result.stdout.strip().splitlines():
            parts = line.strip().split(",")
            if len(parts) >= 3:
                try:
                    gpu_idx = int(parts[0].strip())
                    free_mem = int(parts[1].strip())
                    util_pct = int(parts[2].strip())
                    candidates.append((gpu_idx, free_mem, util_pct))
                except ValueError:
                    continue

        if not candidates:
            return "cuda:0"

        # Prefer GPUs with utilization < 30% (truly idle)
        idle_gpus = [(idx, mem, util) for idx, mem, util in candidates
                     if util < 30]

        # If no idle GPU found, relax to utilization < 70%
        if not idle_gpus:
            idle_gpus = [(idx, mem, util) for idx, mem, util in candidates
                         if util < 70]

        # If still none, use all candidates
        if not idle_gpus:
            idle_gpus = candidates

        # Among qualified GPUs, pick the one with most free memory
        idle_gpus.sort(key=lambda x: -x[1])
        best_gpu, best_free, best_util = idle_gpus[0]

        logger.info(
            f"GPU auto-selection: cuda:{best_gpu} "
            f"(free={best_free} MiB, utilization={best_util}%)"
        )
        return f"cuda:{best_gpu}"
    except Exception:
        return "cuda:0"


def _train_in_subprocess(    blueprint_path: str,
    save_dir: str,
    data_path: Optional[str] = None,
    extra_lib_dirs: Optional[List[str]] = None,
    seed: int = 1,
    device: Optional[str] = None,
    training_config: Optional[Dict[str, Any]] = None,
    env_constants: Optional[Dict[str, Any]] = None,
    timeout_minutes: int = 60,
) -> Dict[str, Any]:
    """Run training in an isolated subprocess to prevent CUDA error cascade.

    If the training subprocess encounters a CUDA device-side assert or other
    fatal GPU error, it dies without corrupting the parent process's CUDA
    context.  The parent process can then continue to the next generation.

    Returns:
        training_stats dict on success.
    Raises:
        RuntimeError on training failure or timeout.
    """
    os.makedirs(save_dir, exist_ok=True)
    result_path = os.path.join(save_dir, "_train_result.json")

    # Clean up any stale result from a previous run
    if os.path.exists(result_path):
        os.remove(result_path)

    # Auto-select free GPU if device is generic "cuda" (no specific index)
    resolved_device = _resolve_training_device(device)
    if resolved_device != device:
        logger.info(
            f"Auto-selected training device: {resolved_device} "
            f"(config specified: {device})"
        )

    spawn_ctx = multiprocessing.get_context("spawn")
    process = spawn_ctx.Process(
        target=_train_subprocess_worker,
        args=(
            blueprint_path,
            save_dir,
            data_path,
            extra_lib_dirs,
            seed,
            resolved_device,
            training_config,
            env_constants,
            result_path,
        ),
    )
    process.start()
    process.join(timeout=timeout_minutes * 60)

    if process.is_alive():
        logger.error("Training subprocess timed out, terminating...")
        process.terminate()
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        raise RuntimeError(
            f"Training timed out after {timeout_minutes} minutes"
        )

    if process.exitcode != 0:
        # Subprocess crashed (e.g., CUDA fatal error, segfault)
        error_msg = f"Training subprocess exited with code {process.exitcode}"
        if os.path.exists(result_path):
            with open(result_path) as f:
                result = json.load(f)
            if not result.get("success"):
                error_msg = result.get("error", error_msg)
                tb = result.get("traceback", "")
                if tb:
                    logger.error(f"Training traceback:\n{tb}")
        raise RuntimeError(error_msg)

    # Read result from file
    if not os.path.exists(result_path):
        raise RuntimeError(
            "Training subprocess completed but produced no result file"
        )

    with open(result_path) as f:
        result = json.load(f)

    if not result.get("success"):
        error_msg = result.get("error", "Unknown training error")
        tb = result.get("traceback", "")
        if tb:
            logger.error(f"Training traceback:\n{tb}")
        raise RuntimeError(error_msg)

    return result["training_stats"]


# ============================================================================
# Full Pipeline: Preflight -> Train -> Evaluate
# ============================================================================

def run_full_pipeline(
    blueprint_path: str,
    results_dir: str,
    extra_lib_dirs: Optional[List[str]] = None,
    data_path: Optional[str] = None,
    seed: int = 1,
    device: Optional[str] = None,
    eval_config: Optional[Dict[str, Any]] = None,
    training_config: Optional[Dict[str, Any]] = None,
    env_constants: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the complete evaluation pipeline for a blueprint.

    This is the main entry point for the evolution framework's evaluation.

    Pipeline:
    1. Preflight checks
    2. Train model from blueprint
    3. Evaluate trained model
    4. Return structured metrics

    Args:
        blueprint_path: Path to the blueprint file (JSON or YAML).
        results_dir: Directory to save all outputs.
        extra_lib_dirs: Directories with generated_lib/ for dynamic modules.
        data_path: Training data CSV path.
        seed: Random seed.
        device: PyTorch device.
        eval_config: Shell evaluation settings from the task configuration,
            including shell_cmd, work_dir, data_path and optional baselines.
        training_config: Training parameters from evolve_config
            (lr, batch_size, num_steps, etc.). Overrides blueprint procedures.
        env_constants: Environment-specific constants (scale, target_return,
            state_dim, etc.) passed through to train_from_blueprint.

    Returns:
        Metrics dict with combined_score, per_budget_gmv, training_stats, etc.
    """
    eval_config = eval_config or {}
    os.makedirs(results_dir, exist_ok=True)
    logger.info(f"Blueprint: {blueprint_path}")
    logger.info(f"Results:   {results_dir}")

    # The published task evaluates offline traffic through its shell command.
    # Reject unsupported settings before starting expensive training.
    configuration_error = None
    if eval_config.get("mode", "shell") != "shell":
        configuration_error = "Only shell evaluation is supported by this release."
    elif not eval_config.get("shell_cmd"):
        configuration_error = (
            "Missing eval.shell_cmd. Use task/auctionnet/evolve_config.yaml "
            "or its sparse variant."
        )
    if configuration_error:
        metrics = {"combined_score": 0.0, "per_budget_gmv": {},
                   "error": configuration_error}
        with open(os.path.join(results_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        return metrics

    # Step 1: Preflight
    logger.info("Running preflight checks...")
    preflight_ok, preflight_msg, _schema = run_preflight_check(
        blueprint_path, extra_lib_dirs
    )
    with open(os.path.join(results_dir, "preflight.log"), "w") as f:
        f.write(preflight_msg)

    if not preflight_ok:
        logger.error(f"Preflight FAILED: {preflight_msg}")
        metrics = {
            "combined_score": 0.0,
            "error": f"Preflight failed: {preflight_msg}",
            "per_budget_gmv": {},
        }
        with open(os.path.join(results_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        return metrics

    logger.info("Preflight passed")

    # Step 2: Train (skip if shell eval handles training externally)
    skip_training = eval_config.get("skip_training", False)

    if skip_training:
        # Shell evaluation mode: the shell script handles both training
        # and evaluation externally.
        logger.info("Skipping internal training (shell eval handles it)")
        training_stats = {"skipped": True, "reason": "shell eval mode"}

        eval_results = _run_shell_evaluation(
            eval_config=eval_config,
            checkpoint_path=None,
            blueprint_path=blueprint_path,
        )

        # Combine training stats + eval results into final metrics
        metrics = {**eval_results, "training_stats": training_stats}
        with open(os.path.join(results_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        return metrics

    logger.info("Training model from blueprint...")
    train_save_dir = os.path.join(results_dir, "model")
    try:
        training_stats = _train_in_subprocess(
            blueprint_path=blueprint_path,
            save_dir=train_save_dir,
            data_path=data_path,
            extra_lib_dirs=extra_lib_dirs,
            seed=seed,
            device=device,
            training_config=training_config,
            env_constants=env_constants,
        )
    except Exception as e:
        logger.error(f"Training failed: {e}")
        metrics = {
            "combined_score": 0.0,
            "error": f"Training failed: {e}",
            "per_budget_gmv": {},
        }
        with open(os.path.join(results_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        return metrics

    # Find the best checkpoint to use for evaluation.
    # Multi-stage training saves a combined_seed_*.pt with all nodes trained
    # across all stages. Single-stage training saves step_N.pt checkpoints.
    # Always prefer the combined checkpoint when it exists, because per-stage
    # checkpoints only contain a subset of nodes (saved via save_nodes).
    all_pt_files = [f for f in os.listdir(train_save_dir) if f.endswith(".pt")]
    if not all_pt_files:
        metrics = {
            "combined_score": 0.0,
            "error": "No checkpoint saved",
            "per_budget_gmv": {},
        }
        with open(os.path.join(results_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        return metrics

    combined_checkpoints = [f for f in all_pt_files if f.startswith("combined_")]
    if combined_checkpoints:
        # Multi-stage training: use the combined checkpoint (all nodes)
        model_path = os.path.join(train_save_dir, combined_checkpoints[-1])
        logger.info(f"Using combined multi-stage checkpoint: {model_path}")
    else:
        # Single-stage training: pick the checkpoint with the highest step number
        def _ckpt_step(name: str) -> int:
            """Extract step number from checkpoint filename for numeric sorting."""
            m = re.search(r"step_(\d+)", name)
            return int(m.group(1)) if m else 0

        step_checkpoints = sorted(all_pt_files, key=_ckpt_step)
        model_path = os.path.join(train_save_dir, step_checkpoints[-1])
        logger.info(f"Using single-stage checkpoint: {model_path}")

    # Step 3: Evaluate
    logger.info(f"Evaluating model: {model_path}")

    eval_results = _run_shell_evaluation(
        eval_config=eval_config,
        checkpoint_path=model_path,
        blueprint_path=blueprint_path,
    )

    # Combine results
    metrics = {
        "combined_score": eval_results.get("combined_score", 0.0),
        "per_budget_gmv": eval_results.get("per_budget_gmv", {}),
        "training_stats": {
            k: v for k, v in training_stats.items() if k != "losses"
        },
        "blueprint": blueprint_path,
    }

    # Propagate error from evaluation stage so it's visible in metrics.json
    if "error" in eval_results:
        metrics["error"] = eval_results["error"]
    # Build text feedback (direction-aware, with task-specific baselines)
    higher_is_better = eval_config.get("higher_is_better", True)
    _bl_per_budget = eval_config.get("baseline_per_budget")
    _bl_combined = eval_config.get("baseline_combined")
    metrics["text_feedback"] = _build_feedback(
        metrics, higher_is_better,
        baseline_per_budget=_bl_per_budget,
        baseline_combined=_bl_combined,
    )

    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Pipeline complete. Combined score: {metrics['combined_score']:.4f}")
    return metrics

def _build_feedback(
    metrics: Dict[str, Any],
    higher_is_better: bool = True,
    baseline_per_budget: Optional[Dict[str, float]] = None,
    baseline_combined: Optional[float] = None,
) -> str:
    """Build text feedback for LLM analysis.

    Provides structured behavioral diagnosis beyond raw scores:
    - Per-budget comparison against external baseline
    - Gap distribution analysis (where the deficit concentrates)
    - Improvement priority ranking (which segments yield biggest gains)
    - Behavioral pattern hints (what the gap pattern implies)

    Args:
        metrics: Evaluation metrics dict.
        higher_is_better: Score direction.
        baseline_per_budget: Task-specific per-budget baseline values.
            Omit comparisons when no task-specific baselines are supplied.
        baseline_combined: Task-specific combined baseline.
            Falls back to sum(baseline_per_budget) if None.
    """
    sections = []

    combined = metrics.get("combined_score", 0)
    per_budget = metrics.get("per_budget_gmv", {})

    # Baselines must be explicitly configured for the current task.
    effective_baseline_per_budget = baseline_per_budget or {}
    effective_baseline_combined = (
        baseline_combined
        if baseline_combined is not None
        else sum(effective_baseline_per_budget.values())
    )

    # ── Metric Definitions (only for tasks using semantic metric names) ──
    # Provide clear explanations when task uses non-standard metric names like score_penalty/Conversions/ExceedRate
    baseline_keys = set(effective_baseline_per_budget.keys()) if effective_baseline_per_budget else set()
    has_auctionnet_metrics = {"score_penalty", "Conversions"}.issubset(
        baseline_keys | set(per_budget)
    )

    if has_auctionnet_metrics:
        metric_definitions = (
            "## Metric Definitions\n"
            "- **score_penalty**: Mean CPA-penalized advertiser score (β=2). Per-advertiser formula: reward if CPA_real <= CPA_constraint; otherwise reward × (CPA_constraint / (CPA_real + 1e-10))^2.\n"
            "  Higher is better. Reflects both conversion volume and CPA compliance severity.\n"
            "- **Conversions**: Mean conversion count across evaluated advertisers. Higher is better.\n"
            "- **ExceedRate**: Fraction of advertisers violating CPA constraint. Lower is better.\n"
            "- **combined**: score_penalty + Conversions (ExceedRate excluded).\n"
            "\n"
        )
        sections.append(metric_definitions)

    # Direction-aware comparison logic:
    # higher_is_better=True:  actual > baseline = good (✅)
    # higher_is_better=False: actual < baseline = good (✅), i.e., lower MAE wins
    # Special case: ExceedRate is always lower_is_better regardless of global setting
    def _is_good(actual: float, baseline: float, metric_name: str = "") -> bool:
        # ExceedRate: lower is better (violation rate should be minimized)
        if metric_name == "ExceedRate":
            return actual <= baseline
        # Default behavior based on higher_is_better flag
        if higher_is_better:
            return actual >= baseline
        return actual <= baseline

    # ── Per-budget breakdown with baseline comparison ──
    # If the baseline keys don't overlap with actual per_budget keys at all
    # (e.g., baseline has "1.5k","2.0k" but data has "0.5","0.75"),
    # skip the per-budget baseline comparison to avoid misleading output.
    baseline_keys = set(effective_baseline_per_budget.keys())
    actual_keys = set(per_budget.keys()) if per_budget else set()
    has_key_overlap = bool(baseline_keys & actual_keys)

    budget_gaps = []  # (budget_key, actual, baseline, deficit_magnitude)
    budget_lines = []
    if not has_key_overlap and per_budget:
        # Keys don't match — just report raw per-budget scores without
        # baseline comparison (avoids showing misleading 0.0 values)
        for budget_key in sorted(per_budget.keys()):
            actual_val = per_budget[budget_key]
            budget_lines.append(f"  {budget_key}: {actual_val:.4f}")
    else:
        for budget_key in sorted(effective_baseline_per_budget.keys()):
            baseline_val = effective_baseline_per_budget[budget_key]
            actual_val = per_budget.get(budget_key, 0.0)
            diff = actual_val - baseline_val
            pct = (diff / baseline_val) * 100 if baseline_val else 0
            is_good = _is_good(actual_val, baseline_val, metric_name=budget_key)
            marker = "✅" if is_good else "❌"
            budget_lines.append(
                f"  {marker} {budget_key}: {actual_val:.4f} vs baseline "
                f"{baseline_val:.4f} ({diff:+.4f}, {pct:+.1f}%)"
            )
            # deficit_magnitude: how far from baseline in the BAD direction
            # higher_is_better: deficit = baseline - actual (positive = bad)
            # lower_is_better:  deficit = actual - baseline (positive = bad)
            # Special case for ExceedRate: lower is better
            if budget_key == "ExceedRate":
                deficit = actual_val - baseline_val
            elif higher_is_better:
                deficit = baseline_val - actual_val
            else:
                deficit = actual_val - baseline_val
            budget_gaps.append((budget_key, actual_val, baseline_val, deficit, pct))
    budget_breakdown = "\n".join(budget_lines) if budget_lines else "N/A"

    direction_note = "" if higher_is_better else " (lower is better)"
    breakdown_label = "Per-metric" if has_auctionnet_metrics else "Per-budget"
    comparison_note = " vs external baseline" if has_key_overlap else ""
    sections.append(
        f"## Evaluation Summary\n"
        f"Combined Score: {combined:.4f}{direction_note}\n"
        f"{breakdown_label} breakdown{comparison_note}:\n{budget_breakdown}"
    )

    if baseline_combined is not None or effective_baseline_per_budget:
        # ── Overall baseline comparison ──
        score_diff = combined - effective_baseline_combined
        if higher_is_better:
            is_better_overall = score_diff > 0
        else:
            is_better_overall = score_diff < 0
        direction = "BETTER" if is_better_overall else "WORSE"
        score_pct = (score_diff / effective_baseline_combined) * 100 if effective_baseline_combined else 0
        sections.append(
            f"## Baseline Comparison\n"
            f"Score: {combined:.4f} vs external baseline {effective_baseline_combined:.4f} "
            f"({score_diff:+.4f}, {score_pct:+.1f}% {direction})"
        )

    # ── Gap Distribution Analysis ──
    # deficit > 0 means this budget level is WORSE than baseline
    # AuctionNet keys denote different metrics, not ordered budget tiers.
    # Their units also differ, so do not sum their deficits or infer budget
    # pacing weaknesses from their alphabetical order.
    if budget_gaps and not has_auctionnet_metrics:
        deficits = [(k, d) for k, _, _, d, _ in budget_gaps if d > 0]
        if deficits:
            total_deficit = sum(d for _, d in deficits)
            # Sort by deficit magnitude (largest first = highest priority)
            deficits_sorted = sorted(deficits, key=lambda x: -x[1])
            priority_lines = []
            for rank, (bk, deficit_val) in enumerate(deficits_sorted, 1):
                contribution_pct = (deficit_val / total_deficit * 100) if total_deficit else 0
                priority_lines.append(
                    f"  {rank}. {bk}: deficit={deficit_val:.2f} "
                    f"(contributes {contribution_pct:.0f}% of total deficit)"
                )
            sections.append(
                f"## Improvement Priority (by deficit magnitude)\n"
                f"Total deficit: {total_deficit:.2f} points across "
                f"{len(deficits)} budget levels\n"
                + "\n".join(priority_lines)
            )

            # ── Behavioral Pattern Diagnosis ──
            # Use deficit percentage to detect patterns
            deficit_pcts = []
            for bk, _, bv, d, _ in budget_gaps:
                if d > 0 and bv > 0:
                    deficit_pcts.append((bk, d / bv * 100))
            if len(deficit_pcts) >= 2:
                pct_values = [p for _, p in deficit_pcts]
                gap_range = max(pct_values) - min(pct_values)
                diagnosis_lines = []
                if gap_range < 3.0:
                    diagnosis_lines.append(
                        "- **Uniform deficit**: All budget levels underperform "
                        "by similar %. The bottleneck is likely in shared "
                        "representation/feature extraction, not budget-specific logic."
                    )
                else:
                    # Find which end is worse (sort by budget key)
                    deficit_pcts_sorted = sorted(deficit_pcts, key=lambda x: x[0])
                    low_budget_deficit_pct = deficit_pcts_sorted[0][1]
                    high_budget_deficit_pct = deficit_pcts_sorted[-1][1]
                    if low_budget_deficit_pct > high_budget_deficit_pct + 3:
                        diagnosis_lines.append(
                            "- **Low-budget weakness**: Tight budget levels "
                            "underperform more. The model may be too aggressive "
                            "(overbidding/overspending when budget is limited)."
                        )
                    elif high_budget_deficit_pct > low_budget_deficit_pct + 3:
                        diagnosis_lines.append(
                            "- **High-budget weakness**: Relaxed budget levels "
                            "underperform more. The model may be too conservative "
                            "(underbidding/under-utilizing available budget)."
                        )
                    else:
                        diagnosis_lines.append(
                            "- **Mid-budget weakness**: Middle budget levels "
                            "are weakest. Budget-conditional scaling may not "
                            "interpolate well between extremes."
                        )
                if diagnosis_lines:
                    sections.append(
                        "## Behavioral Pattern Diagnosis\n"
                        + "\n".join(diagnosis_lines)
                    )

    # ── Training Stats ──
    training = metrics.get("training_stats", {})
    if training:
        loss_start = training.get("loss_start", "N/A")
        loss_end = training.get("loss_end", "N/A")
        loss_min = training.get("loss_min", "N/A")
        reduction_pct = training.get("loss_reduction_pct", "N/A")
        sections.append(
            f"## Training\n"
            f"Loss: {loss_start} → {loss_end} "
            f"(min={loss_min}, reduction={reduction_pct}%)"
        )

    return "\n\n".join(sections)


# ============================================================================
# CLI Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Blueprint training and evaluation"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Task YAML with offline evaluation, training and data settings",
    )
    parser.add_argument(
        "--blueprint", type=str, required=True,
        help="Path to blueprint file (JSON or YAML)",
    )
    parser.add_argument(
        "--results_dir", type=str, default="results",
        help="Directory for results output",
    )
    parser.add_argument(
        "--extra_lib_dir", type=str, default=None,
        help="Extra directory for generated modules",
    )
    parser.add_argument(
        "--data_path", type=str, default=None,
        help="Training data CSV path",
    )
    parser.add_argument(
        "--seed", type=int, default=1,
    )
    parser.add_argument(
        "--device", type=str, default=None,
    )
    parser.add_argument(
        "--preflight_only", action="store_true",
        help="Only run preflight checks, skip training and evaluation",
    )
    args = parser.parse_args()

    extra_lib_dirs = [args.extra_lib_dir] if args.extra_lib_dir else None

    if args.preflight_only:
        ok, msg, _schema = run_preflight_check(args.blueprint, extra_lib_dirs)
        print(f"Preflight {'PASSED' if ok else 'FAILED'}: {msg}")
        sys.exit(0 if ok else 1)

    config = {}
    if args.config:
        import yaml
        with open(args.config, "r", encoding="utf-8") as source:
            config = yaml.safe_load(source) or {}
    eval_config = dict(config.get("eval") or {})
    for key in ("work_dir", "shell_cmd"):
        if isinstance(eval_config.get(key), str):
            eval_config[key] = os.path.expandvars(eval_config[key])
    if config.get("eval_data_path"):
        eval_config["data_path"] = os.path.expandvars(config["eval_data_path"])
    if eval_config.get("mode", "shell") != "shell" or not eval_config.get("shell_cmd"):
        parser.error(
            "Configure offline shell evaluation with "
            "--config task/auctionnet/evolve_config.yaml (or its sparse variant). "
            "Use runner.evolve_runner for the supplied seed."
        )

    metrics = run_full_pipeline(
        blueprint_path=args.blueprint,
        results_dir=args.results_dir,
        extra_lib_dirs=extra_lib_dirs,
        data_path=args.data_path or os.path.expandvars(config.get("data_path", "")) or None,
        seed=args.seed,
        device=args.device or config.get("device"),
        eval_config=eval_config,
        training_config=config.get("training"),
        env_constants=config.get("env_constants"),
    )

    print(f"\nFinal combined_score: {metrics['combined_score']:.4f}")
    if metrics.get("error"):
        parser.exit(1, f"Training/evaluation failed: {metrics['error']}\n")


if __name__ == "__main__":
    main()
