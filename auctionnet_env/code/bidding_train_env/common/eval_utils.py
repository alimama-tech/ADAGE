"""Evaluation helpers for ADAGE's AuctionNet integration.

Adapted for ADAGE from the Apache-2.0-licensed AuctionNet evaluation
workflow. See NOTICE for attribution.
"""

import math

import numpy as np


def make_empty_history():
    """Create the history container for one advertiser episode."""
    return {
        "timeStep_index": 0,
        "historyBids": [],
        "historyAuctionResult": [],
        "historyImpressionResult": [],
        "historyLeastWinningCost": [],
        "historyPValueInfo": [],
    }


def update_history(
    history,
    p_value,
    p_value_sigma,
    bid,
    least_winning_cost,
    tick_status,
    tick_cost,
    tick_conversion,
):
    """Append one simulated auction timestep to an episode history."""
    history["historyPValueInfo"].append(
        np.column_stack((p_value, p_value_sigma))
    )
    history["historyBids"].append(bid)
    history["historyLeastWinningCost"].append(least_winning_cost)
    history["historyAuctionResult"].append(
        np.column_stack((tick_status, tick_status, tick_cost))
    )
    history["historyImpressionResult"].append(
        np.column_stack((tick_conversion, tick_conversion))
    )


def trim_over_budget(
    bid,
    agent,
    env,
    p_value,
    p_value_sigma,
    least_winning_cost,
):
    """Drop winning bids until their cost fits the remaining budget."""
    _, tick_cost, tick_status, tick_conversion = env.simulate_ad_bidding(
        p_value, p_value_sigma, bid, least_winning_cost
    )
    over_cost_ratio = max(
        (np.sum(tick_cost) - agent.remaining_budget)
        / (np.sum(tick_cost) + 1e-4),
        0,
    )

    while over_cost_ratio > 0:
        winning_indices = np.where(tick_status == 1)[0]
        drop_count = int(math.ceil(len(winning_indices) * over_cost_ratio))
        dropped_indices = np.random.choice(
            winning_indices, drop_count, replace=False
        )
        bid[dropped_indices] = 0
        _, tick_cost, tick_status, tick_conversion = env.simulate_ad_bidding(
            p_value, p_value_sigma, bid, least_winning_cost
        )
        over_cost_ratio = max(
            (np.sum(tick_cost) - agent.remaining_budget)
            / (np.sum(tick_cost) + 1e-4),
            0,
        )

    return bid, tick_cost, tick_status, tick_conversion


def compute_penalized_score(reward, cpa, cpa_constraint, beta=2):
    """Apply the AuctionNet CPA penalty to an advertiser's reward."""
    if cpa <= cpa_constraint:
        return reward
    return (cpa_constraint / (cpa + 1e-10)) ** beta * reward
