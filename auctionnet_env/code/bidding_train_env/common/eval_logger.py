"""Logging and metric aggregation for ADAGE's AuctionNet evaluation."""

import json
import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from bidding_train_env.common.eval_utils import compute_penalized_score


def setup_logger(name: str = __name__) -> logging.Logger:
    """Return a consistently formatted evaluation logger."""
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "[%(asctime)s] [%(name)s] [%(filename)s(%(lineno)d)] "
            "[%(levelname)s] %(message)s"
        ),
    )
    return logging.getLogger(name)


def log_eval_config(
    logger: logging.Logger,
    model_type: str,
    param_file: Optional[str],
    ckpt_dir: str,
    train_params: dict,
    data_path: str,
    model_param: dict,
    checkpoint_path: str,
) -> None:
    """Write the resolved evaluation configuration at startup."""
    logger.info("Model type: %s", model_type.upper())
    if param_file:
        logger.info("Loading training params from: %s", param_file)
        logger.info("Training params: %s", json.dumps(train_params, indent=2))
    else:
        logger.warning("No _param.txt found in %s; using defaults", ckpt_dir)
    logger.info("Test data: %s", data_path)
    logger.info("Inference parameters: %s", json.dumps(model_param, indent=2))
    logger.info("Evaluating checkpoint: %s", checkpoint_path)


def log_advertiser_result(
    logger: logging.Logger,
    reward: float,
    cost: float,
    actual_cpa: float,
    cpa_limit: float,
    score_beta2: float,
    score_beta5: float,
) -> None:
    """Write one advertiser's aggregate evaluation metrics."""
    logger.info(
        "Reward: %.4f | Cost: %.4f | CPA-real: %.4f | "
        "CPA-constraint: %.4f | Score(β=2): %.4f | Score(β=5): %.4f",
        reward,
        cost,
        actual_cpa,
        cpa_limit,
        score_beta2,
        score_beta5,
    )


def log_overall_results(
    logger: logging.Logger,
    score_beta2: float,
    score_beta5: float,
    conversion: float,
    exceed_ratio: float,
) -> None:
    """Write aggregate metrics for an evaluation period."""
    logger.info(
        "Period Score(β=2): %.4f | Score(β=5): %.4f",
        score_beta2,
        score_beta5,
    )
    logger.info(
        "Avg Conversion: %.4f | Exceed rate: %.4f",
        conversion,
        exceed_ratio,
    )


def log_final_results(
    logger: logging.Logger,
    score_beta2: float,
    score_beta5: float,
    conversion: float,
    exceed_ratio: float,
) -> None:
    """Write the final machine-parseable summary line."""
    logger.info(
        "Final Results => Score(β=2): %.4f | Score(β=5): %.4f | "
        "Conversion: %.4f | Exceed: %.4f",
        score_beta2,
        score_beta5,
        conversion,
        exceed_ratio,
    )


@dataclass
class EvalStats:
    """Accumulate advertiser metrics and return their arithmetic means."""

    logger: Optional[logging.Logger] = None
    total_score_beta2: float = 0.0
    total_score_beta5: float = 0.0
    total_conversion: float = 0.0
    exceed_count: int = 0
    num_advertisers: int = 0

    def record_advertiser(self, rewards: np.ndarray, agent) -> None:
        """Add one advertiser's result to the aggregate."""
        reward = float(np.sum(rewards))
        cost = float(agent.budget - agent.remaining_budget)
        actual_cpa = cost / (reward + 1e-10)
        cpa_limit = float(agent.cpa)
        score_beta2 = compute_penalized_score(
            reward, actual_cpa, cpa_limit, beta=2
        )
        score_beta5 = compute_penalized_score(
            reward, actual_cpa, cpa_limit, beta=5
        )

        self.total_score_beta2 += score_beta2
        self.total_score_beta5 += score_beta5
        self.total_conversion += reward
        self.exceed_count += int(actual_cpa > cpa_limit)
        self.num_advertisers += 1

        if self.logger:
            log_advertiser_result(
                self.logger,
                reward,
                cost,
                actual_cpa,
                cpa_limit,
                score_beta2,
                score_beta5,
            )

    def summarize(self) -> Tuple[float, float, float, float]:
        """Return mean beta-2 score, beta-5 score, conversion, and exceed rate."""
        if not self.num_advertisers:
            raise ValueError("cannot summarize an empty evaluation")
        count = float(self.num_advertisers)
        return (
            self.total_score_beta2 / count,
            self.total_score_beta5 / count,
            self.total_conversion / count,
            self.exceed_count / count,
        )
