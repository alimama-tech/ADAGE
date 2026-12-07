"""Action prediction head for Decision Transformer blueprint graphs.

ActionHead takes the transformer's state-position hidden representation
and predicts actions. This is a thin linear layer with optional tanh
activation.

Separating the head from the transformer core allows the LLM to:
- Replace it with a different prediction strategy (e.g., MLP, mixture)
- Add auxiliary heads (value estimation, reward prediction) that share
  the same transformer output
- Modify the head independently without touching the transformer

Usage in blueprint:
    class_path: "lib.modules.dt.dt_head.ActionHead"
"""

import torch
import torch.nn as nn


class ActionHead(nn.Module):
    """Predict actions from transformer hidden representations.

    A single linear layer mapping from embed_dim to act_dim, with
    optional tanh activation for bounded action spaces.

    Args:
        embed_dim: Transformer hidden dimension (e.g., 64).
        act_dim: Action dimension (e.g., 1).
        action_tanh: Whether to apply tanh to bound outputs.
    """

    def __init__(
        self, embed_dim: int = 64, act_dim: int = 1, action_tanh: bool = False
    ):
        super().__init__()
        layers = [nn.Linear(embed_dim, act_dim)]
        if action_tanh:
            layers.append(nn.Tanh())
        self.predict_action = nn.Sequential(*layers)

    def forward(self, transformer_output: torch.Tensor) -> torch.Tensor:
        """Predict actions from transformer state-position outputs.

        Args:
            transformer_output: Hidden representations (B, T, embed_dim).

        Returns:
            Predicted actions (B, T, act_dim).
        """
        return self.predict_action(transformer_output)
