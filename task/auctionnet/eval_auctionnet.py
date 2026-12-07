"""
AuctionNet evaluation script using GraphExecutor model.

Uses the AuctionNet evaluation environment (OfflineEnv, TestDataLoader) but
loads the model via our GraphExecutor — no checkpoint format conversion needed.

Usage:
    python task/auctionnet/eval_auctionnet.py \
        --checkpoint path/to/combined_seed_1.pt \
        --blueprint path/to/blueprint.json \
        --budget_rate 1.0 \
        --device cuda:0

    Or via the shell wrapper (eval_single_evolve.sh) for parallel multi-budget eval.
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

# Add the AuctionNet code path for the environment and dataloader.
# The bundled ``auctionnet_env/`` directory holds ``code/bidding_train_env`` and
# the ``data/`` datasets.  Set AUCTIONNET_ROOT to override the location when
# the datasets live outside the repository:
#   export AUCTIONNET_ROOT=/path/to/auctionnet
REPO_ROOT = Path(__file__).resolve().parents[2]
AUCTIONNET_ROOT = os.environ.get("AUCTIONNET_ROOT", "").strip() or str(
    REPO_ROOT / "auctionnet_env"
)
if not os.path.isdir(os.path.join(AUCTIONNET_ROOT, "code")):
    raise SystemExit(
        f"AuctionNet code not found under {AUCTIONNET_ROOT}/code.\n"
        "Set AUCTIONNET_ROOT to your local AuctionNet checkout, e.g.\n"
        "  export AUCTIONNET_ROOT=/path/to/auctionnet"
    )
sys.path.insert(0, os.path.join(AUCTIONNET_ROOT, "code"))

# Add the repository root for local imports.
PROJECT_ROOT = str(REPO_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from bidding_train_env.dataloader.test_dataloader import TestDataLoader
from bidding_train_env.environment.offline_env import OfflineEnv
import bidding_train_env.common.eval_utils as eu
import bidding_train_env.common.eval_logger as el

logger = el.setup_logger(__name__)


class GraphExecutorBiddingStrategy:
    """Bidding strategy using GraphExecutor-loaded model.

    Supports both DT-style algorithms (autoregressive context window
    with RTG decay) and direct-action algorithms like IQL (simple
    state → Actor(state) → action inference).  The algorithm style
    is auto-detected from the blueprint's declared ``train.inputs``.
    """

    def __init__(self, model_name, model_param, budget, cpa, category):
        self.budget = budget
        self.remaining_budget = budget
        self.cpa = cpa
        self.category = category

        device = model_param.get("device", "cpu")
        self.device = torch.device(device)

        # Load blueprint and build GraphExecutor
        blueprint_path = model_param["blueprint_path"]
        checkpoint_path = os.path.join(model_param["save_dir"], model_name)
        normalize_path = os.path.join(model_param["save_dir"], "normalize_dict.pkl")

        from executor import GraphExecutor, Blueprint

        bp = Blueprint.from_yaml(blueprint_path)
        self.constants = bp.constants

        self.scale = model_param.get("scale", self.constants.get("scale", 2000))
        self.target_return = model_param.get("target_return", self.constants.get("target_return", 4.0))
        self.max_length = self.constants.get("context_length", 20)
        self.state_dim = self.constants.get("state_dim", 16)
        self.act_dim = self.constants.get("act_dim", 1)
        self.max_ep_len = self.constants.get("max_ep_len", 96)

        # Detect algorithm style from blueprint structure.
        # DT:     has returns_to_go+timesteps inputs AND no planner node
        # AIGB:   has "predicted_next_states" node (two-stage planner→invdyn)
        # Direct: everything else (IQL, etc.)
        declared_inputs = set(getattr(bp, "train_inputs", []))
        graph_nodes = set(bp.nodes.keys()) if bp.nodes else set()
        has_rtg_timesteps = "returns_to_go" in declared_inputs and "timesteps" in declared_inputs
        self.is_aigb_style = "predicted_next_states" in graph_nodes
        self.is_dt_style = has_rtg_timesteps and not self.is_aigb_style
        if self.is_dt_style:
            self.name = "GraphExecutor-DT-Strategy"
        elif self.is_aigb_style:
            self.name = "GraphExecutor-AIGB-Strategy"
        else:
            self.name = "GraphExecutor-DirectAction-Strategy"

        # Load normalization stats
        with open(normalize_path, "rb") as f:
            normalize_dict = pickle.load(f)
        self.state_mean = torch.tensor(normalize_dict["state_mean"], dtype=torch.float32).to(self.device)
        self.state_std = torch.tensor(normalize_dict["state_std"], dtype=torch.float32).to(self.device)
        self.state_std = torch.clamp(self.state_std, min=1e-6)

        # Build executor and load checkpoint
        extra_lib_dirs = []
        search_dir = os.path.dirname(os.path.abspath(blueprint_path))
        for _ in range(5):
            candidate = os.path.join(search_dir, "generated_lib")
            if os.path.isdir(candidate):
                extra_lib_dirs.append(search_dir)
                break
            parent = os.path.dirname(search_dir)
            if parent == search_dir:
                break
            search_dir = parent

        self.executor = GraphExecutor(
            blueprint=bp,
            extra_lib_dirs=extra_lib_dirs if extra_lib_dirs else None,
            device=self.device,
        )
        self.executor.load(checkpoint_path)
        self.executor.eval()
        style_name = "DT" if self.is_dt_style else ("AIGB" if self.is_aigb_style else "direct-action")
        logger.info(f"GraphExecutor model loaded from {checkpoint_path} "
                     f"(style={style_name})")

        self.init_eval()

    def init_eval(self):
        """Reset evaluation state for a new episode."""
        self.eval_states = None
        self.eval_actions = torch.zeros((0, self.act_dim), dtype=torch.float32).to(self.device)
        self.eval_rewards = torch.zeros(0, dtype=torch.float32).to(self.device)
        self.eval_target_return = None
        self.eval_timesteps = torch.tensor(0, dtype=torch.long).reshape(1, 1).to(self.device)

    def take_actions(self, state, target_return=None, pre_reward=None):
        """Take action given current state.

        - DT-style: autoregressive context window with RTG decay.
        - AIGB-style: state + rtg → planner → invdyn → clamp(0).
        - Direct-action (IQL, etc.): state → Actor → clamp(0).
        """
        with torch.no_grad():
            if self.is_dt_style:
                return self._take_actions_dt(state, target_return, pre_reward)
            elif self.is_aigb_style:
                return self._take_actions_aigb(state, target_return)
            else:
                return self._take_actions_direct(state)

    def _take_actions_aigb(self, state, target_return=None):
        """AIGB inference via full graph execution."""
        state_tensor = torch.tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0).unsqueeze(0)  # (1, 1, state_dim)
        normalized = (state_tensor - self.state_mean) / self.state_std
        tr = target_return if target_return is not None else self.target_return
        rtg_tensor = torch.tensor(
            [[[tr / self.scale]]], dtype=torch.float32, device=self.device
        )
        graph_inputs = {
            "states": normalized,
            "actions": torch.zeros(1, 1, self.act_dim, device=self.device),
            "returns_to_go": rtg_tensor,
            "attention_mask": torch.ones(1, 1, device=self.device),
        }
        outputs = self.executor.execute_graph(graph_inputs)
        action = outputs["predicted_actions"].squeeze().detach().cpu().numpy()
        return np.clip(action, 0, None)

    def _take_actions_direct(self, state):
        """Direct-action inference via full graph execution."""
        state_tensor = torch.tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0).unsqueeze(0)  # (1, 1, state_dim)
        normalized = (state_tensor - self.state_mean) / self.state_std
        graph_inputs = {
            "states": normalized,
            "actions": torch.zeros(1, 1, self.act_dim, device=self.device),
            "attention_mask": torch.ones(1, 1, device=self.device),
        }
        outputs = self.executor.execute_graph(graph_inputs)
        action = outputs["predicted_actions"].squeeze().detach().cpu().numpy()
        return np.clip(action, 0, None)

    def _take_actions_dt(self, state, target_return=None, pre_reward=None):
        """DT-style inference: autoregressive context window + RTG decay."""
        if self.eval_states is None:
            self.eval_states = torch.from_numpy(state).reshape(1, self.state_dim).to(self.device)
            ep_return = target_return if target_return is not None else self.target_return
            self.eval_target_return = torch.tensor(
                ep_return / self.scale, dtype=torch.float32
            ).reshape(1, 1).to(self.device)
        else:
            assert pre_reward is not None
            cur_state = torch.from_numpy(state).reshape(1, self.state_dim).to(self.device)
            self.eval_states = torch.cat([self.eval_states, cur_state], dim=0)
            self.eval_rewards[-1] = pre_reward / self.scale
            pred_return = self.eval_target_return[0, -1] - (pre_reward / self.scale)
            self.eval_target_return = torch.cat(
                [self.eval_target_return, pred_return.reshape(1, 1)], dim=1
            )
            self.eval_timesteps = torch.cat(
                [self.eval_timesteps,
                 (self.eval_timesteps[:, -1:] + 1)], dim=1
            )

        self.eval_actions = torch.cat(
            [self.eval_actions, torch.zeros(1, self.act_dim).to(self.device)], dim=0
        )
        self.eval_rewards = torch.cat(
            [self.eval_rewards, torch.zeros(1).to(self.device)]
        )

        action = self._get_action(
            (self.eval_states.to(dtype=torch.float32) - self.state_mean) / self.state_std,
            self.eval_actions.to(dtype=torch.float32),
            self.eval_rewards.to(dtype=torch.float32),
            self.eval_target_return.to(dtype=torch.float32),
            self.eval_timesteps.to(dtype=torch.long),
        )
        self.eval_actions[-1] = action
        return action.detach().cpu().numpy()

    def _get_action(self, states, actions, rewards, returns_to_go, timesteps):
        """Run DT-style forward pass through GraphExecutor."""
        states = states.reshape(1, -1, self.state_dim)
        actions = actions.reshape(1, -1, self.act_dim)
        rewards = rewards.reshape(1, -1, 1)
        returns_to_go = returns_to_go.reshape(1, -1, 1)
        timesteps = timesteps.reshape(1, -1)

        if states.shape[1] > self.max_length:
            states = states[:, -self.max_length:]
            actions = actions[:, -self.max_length:]
            rewards = rewards[:, -self.max_length:]
            returns_to_go = returns_to_go[:, -self.max_length:]
            timesteps = timesteps[:, -self.max_length:]

        timesteps = timesteps.clamp(0, self.max_ep_len - 1)

        seq_len = states.shape[1]
        padding = self.max_length - seq_len
        attention_mask = torch.cat([
            torch.zeros(1, padding, dtype=torch.long, device=self.device),
            torch.ones(1, seq_len, dtype=torch.long, device=self.device),
        ], dim=1)

        states = torch.cat([
            torch.zeros(1, padding, self.state_dim, device=self.device),
            states
        ], dim=1)
        actions = torch.cat([
            torch.zeros(1, padding, self.act_dim, device=self.device),
            actions
        ], dim=1)
        rewards = torch.cat([
            torch.zeros(1, padding, 1, device=self.device),
            rewards
        ], dim=1)
        returns_to_go = torch.cat([
            torch.zeros(1, padding, 1, device=self.device),
            returns_to_go
        ], dim=1)
        timesteps = torch.cat([
            torch.zeros(1, padding, dtype=torch.long, device=self.device),
            timesteps
        ], dim=1)

        graph_inputs = {
            "states": states,
            "actions": actions,
            "rewards": rewards,
            "dones": torch.zeros(1, self.max_length, dtype=torch.long, device=self.device),
            "returns_to_go": returns_to_go,
            "timesteps": timesteps,
            "attention_mask": attention_mask,
        }
        outputs = self.executor.execute_graph(graph_inputs)
        predicted_actions = outputs["predicted_actions"]
        return predicted_actions[0, -1]

    def reset(self):
        self.remaining_budget = self.budget

    def bidding(self, timeStepIndex, pValues, pValueSigmas, historyPValueInfo, historyBid,
                historyAuctionResult, historyImpressionResult, historyLeastWinningCost):
        """Generate bids for current timestep (same state construction as the AuctionNet baseline)."""
        time_left = (48 - timeStepIndex) / 48
        budget_left = self.remaining_budget / self.budget if self.budget > 0 else 0

        history_xi = [result[:, 0] for result in historyAuctionResult]
        history_pValue = [result[:, 0] for result in historyPValueInfo]
        history_conversion = [result[:, 1] for result in historyImpressionResult]

        historical_xi_mean = np.mean([np.mean(xi) for xi in history_xi]) if history_xi else 0
        historical_conversion_mean = np.mean(
            [np.mean(r) for r in history_conversion]) if history_conversion else 0
        historical_LeastWinningCost_mean = np.mean(
            [np.mean(p) for p in historyLeastWinningCost]) if historyLeastWinningCost else 0
        historical_pValues_mean = np.mean(
            [np.mean(v) for v in history_pValue]) if history_pValue else 0
        historical_bid_mean = np.mean(
            [np.mean(b) for b in historyBid]) if historyBid else 0

        def mean_of_last_n(history, n):
            last_n = history[max(0, len(history) - n):]
            return np.mean([np.mean(d) for d in last_n]) if last_n else 0

        last_three_xi_mean = mean_of_last_n(history_xi, 3)
        last_three_conversion_mean = mean_of_last_n(history_conversion, 3)
        last_three_LeastWinningCost_mean = mean_of_last_n(historyLeastWinningCost, 3)
        last_three_pValues_mean = mean_of_last_n(history_pValue, 3)
        last_three_bid_mean = mean_of_last_n(historyBid, 3)

        current_pValues_mean = np.mean(pValues)
        current_pv_num = len(pValues)
        historical_pv_num_total = sum(len(b) for b in historyBid) if historyBid else 0
        last_three_pv_num_total = sum(
            len(historyBid[i]) for i in range(max(0, timeStepIndex - 3), timeStepIndex)
        ) if historyBid else 0

        test_state = np.array([
            time_left, budget_left, historical_bid_mean, last_three_bid_mean,
            historical_LeastWinningCost_mean, historical_pValues_mean,
            historical_conversion_mean, historical_xi_mean,
            last_three_LeastWinningCost_mean, last_three_pValues_mean,
            last_three_conversion_mean, last_three_xi_mean,
            current_pValues_mean, current_pv_num, last_three_pv_num_total,
            historical_pv_num_total,
        ], dtype=np.float32)

        if timeStepIndex == 0:
            self.init_eval()

        pre_reward = sum(history_conversion[-1]) if history_conversion else None
        alpha = self.take_actions(test_state, target_return=self.target_return, pre_reward=pre_reward)
        # alpha is offset from pValue: alpha=0 means bid=pValue (baseline behavior)
        # Keep bids positive; alpha_clip_max=None disables the upper clip.
        clip_max = self.constants.get("alpha_clip_max", 10.0)
        alpha = np.clip(alpha, -0.9, clip_max)
        bids = (1 + alpha) * pValues
        return bids


def simulate_timestep(agent, env, pValue, pValueSigma, leastWinningCost, history):
    """Simulate one timestep of bidding (copied from the AuctionNet Eval.py)."""
    bid = agent.bidding(
        history["timeStep_index"], pValue, pValueSigma,
        history["historyPValueInfo"], history["historyBids"],
        history["historyAuctionResult"], history["historyImpressionResult"],
        history["historyLeastWinningCost"],
    )
    bid, tick_cost, tick_status, tick_conversion = eu.trim_over_budget(
        bid, agent, env, pValue, pValueSigma, leastWinningCost
    )
    agent.remaining_budget -= np.sum(tick_cost)
    eu.update_history(
        history, pValue, pValueSigma, bid, leastWinningCost,
        tick_status, tick_cost, tick_conversion,
    )
    return np.sum(tick_conversion)


def run_test(data_path, model_param):
    """Core evaluation loop using GraphExecutor model."""
    data_loader = TestDataLoader(file_path=data_path)
    env = OfflineEnv()
    stats = el.EvalStats(logger=logger)

    for key in data_loader.keys:
        num_steps, pValues, pValueSigmas, leastWinningCosts, budget, cpa, category = data_loader.mock_data(key)
        agent = GraphExecutorBiddingStrategy(
            model_name=model_param["model_name"],
            model_param=model_param,
            budget=budget * model_param.get("budget_rate", 1.0),
            cpa=cpa,
            category=category,
        )
        history = eu.make_empty_history()
        rewards = np.zeros(num_steps)
        for step in range(num_steps):
            history["timeStep_index"] = step
            rewards[step] = simulate_timestep(
                agent, env, pValues[step], pValueSigmas[step],
                leastWinningCosts[step], history,
            )
        stats.record_advertiser(rewards, agent)

    logger.info("Evaluated %d/%d advertiser groups", len(data_loader.keys), len(data_loader.keys))
    results = stats.summarize()
    el.log_overall_results(logger, *results)
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="AuctionNet evaluation with GraphExecutor model")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--blueprint", default=None, help="Path to blueprint JSON (auto-detected from param.json if not specified)")
    parser.add_argument("--budget_rate", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data", default=None, help="Test data path")
    parser.add_argument("--target_return", type=float, default=None)
    parser.add_argument("--scale", type=float, default=5000, help="Reward/RTG normalization scale (env constant)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Fix random seed for reproducible evaluation
    # The AuctionNet OfflineEnv uses np.random.normal and np.random.binomial,
    # and eval_utils.trim_over_budget uses np.random.choice.
    # Without a fixed seed, evaluation scores vary ~2-3% between runs.
    np.random.seed(42)
    torch.manual_seed(42)

    checkpoint_path = os.path.abspath(args.checkpoint)
    checkpoint_dir = os.path.dirname(checkpoint_path)
    model_name = os.path.basename(checkpoint_path)

    # Auto-detect blueprint path from param.json
    blueprint_path = args.blueprint
    if blueprint_path is None:
        param_json_path = os.path.join(checkpoint_dir, "param.json")
        if os.path.exists(param_json_path):
            with open(param_json_path, "r") as f:
                param_config = json.load(f)
            blueprint_path = param_config.get("blueprint")
        if blueprint_path is None:
            print("ERROR: --blueprint not specified and cannot auto-detect from param.json")
            sys.exit(1)

    # Resolve data path
    data_path = args.data
    if data_path is None:
        data_path = os.path.join(AUCTIONNET_ROOT, "data/traffic/period-x.csv")

    # Resolve target_return and scale from CLI args (not from blueprint)
    target_return = args.target_return if args.target_return is not None else 4.0
    scale = args.scale

    model_param = {
        "save_dir": checkpoint_dir,
        "model_name": model_name,
        "blueprint_path": blueprint_path,
        "device": args.device,
        "budget_rate": args.budget_rate,
        "target_return": target_return,
        "scale": scale,
    }

    logger.info(f"Checkpoint: {checkpoint_path}")
    logger.info(f"Blueprint:  {blueprint_path}")
    logger.info(f"Budget rate: {args.budget_rate}")
    logger.info(f"Device:     {args.device}")
    logger.info(f"Target return: {target_return}")

    results = run_test(data_path, model_param)
    el.log_final_results(logger, *results)


if __name__ == "__main__":
    main()
