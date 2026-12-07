"""Modular encoders for Decision Transformer blueprint graphs.

Each encoder projects one input stream (states, actions, or returns-to-go)
into the shared embedding space and adds a learned timestep embedding.

These modules expose intermediate representations that the LLM can
freely rewire, share, or replace during evolution — unlike the monolithic
DecisionTransformer which hides all internals.

Usage in blueprint:
    class_path: "lib.modules.dt.dt_encoder.StateEncoder"
    class_path: "lib.modules.dt.dt_encoder.ActionEncoder"
    class_path: "lib.modules.dt.dt_encoder.RTGEncoder"
"""

import torch
import torch.nn as nn


class StateEncoder(nn.Module):
    """Encode raw state features into the transformer embedding space.

    Applies a linear projection followed by a learned timestep embedding.

    Args:
        state_dim: Dimension of raw state features (e.g., 16).
        embed_dim: Transformer hidden dimension (e.g., 64).
        max_ep_len: Maximum episode length for timestep embedding (e.g., 48).
    """

    def __init__(self, state_dim: int, embed_dim: int, max_ep_len: int = 48):
        super().__init__()
        self.embed_state = nn.Linear(state_dim, embed_dim)
        self.embed_timestep = nn.Embedding(max_ep_len, embed_dim)

    def forward(
        self, states: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        """Encode states with timestep information.

        Args:
            states: Raw state features (B, T, state_dim).
            timesteps: Integer timestep indices (B, T).

        Returns:
            State embeddings (B, T, embed_dim).
        """
        return self.embed_state(states) + self.embed_timestep(timesteps)


class ActionEncoder(nn.Module):
    """Encode raw action values into the transformer embedding space.

    Applies a linear projection followed by a learned timestep embedding.

    Args:
        act_dim: Action dimension (e.g., 1).
        embed_dim: Transformer hidden dimension (e.g., 64).
        max_ep_len: Maximum episode length for timestep embedding (e.g., 48).
    """

    def __init__(self, act_dim: int, embed_dim: int, max_ep_len: int = 48):
        super().__init__()
        self.embed_action = nn.Linear(act_dim, embed_dim)
        self.embed_timestep = nn.Embedding(max_ep_len, embed_dim)

    def forward(
        self, actions: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        """Encode actions with timestep information.

        Args:
            actions: Action values (B, T, act_dim).
            timesteps: Integer timestep indices (B, T).

        Returns:
            Action embeddings (B, T, embed_dim).
        """
        return self.embed_action(actions) + self.embed_timestep(timesteps)


class RTGEncoder(nn.Module):
    """Encode returns-to-go into the transformer embedding space.

    Applies a linear projection followed by a learned timestep embedding.

    Args:
        embed_dim: Transformer hidden dimension (e.g., 64).
        max_ep_len: Maximum episode length for timestep embedding (e.g., 48).
    """

    def __init__(self, embed_dim: int, max_ep_len: int = 48):
        super().__init__()
        self.embed_return = nn.Linear(1, embed_dim)
        self.embed_timestep = nn.Embedding(max_ep_len, embed_dim)

    def forward(
        self, returns_to_go: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        """Encode returns-to-go with timestep information.

        Args:
            returns_to_go: RTG values (B, T, 1).
            timesteps: Integer timestep indices (B, T).

        Returns:
            RTG embeddings (B, T, embed_dim).
        """
        return self.embed_return(returns_to_go) + self.embed_timestep(timesteps)
