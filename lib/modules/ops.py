"""Canonical utility operators for blueprint computation graphs.

These operators handle common tensor operations that the LLM frequently
needs but shouldn't have to re-create each generation. Each is a minimal
nn.Module with a clear forward() interface.

Usage in blueprints:
    class_path: "lib.modules.ops.Identity"
    class_path: "lib.modules.ops.Add"
    class_path: "lib.modules.ops.Concat" 
    etc.
"""

import torch
import torch.nn as nn


class Identity(nn.Module):
    """Pass-through operator that returns its input unchanged.

    Useful as a no-op node in blueprint graphs, e.g. when the loss node
    needs to simply forward a single computed loss without modification.

    Wire its input as ``inputs: {x: some_node}``.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class Add(nn.Module):
    """Element-wise addition of two tensors (residual connection).

    The most common operation in blueprint graphs. Use this instead of
    creating a new AddTensors/ResidualAdd/SumTensor operator.
    """

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + b


class WeightedAdd(nn.Module):
    """Learnable weighted addition: output = alpha * a + (1 - alpha) * b.

    A trainable residual connection where the model learns how much of
    each input to use. Recommended for balancing two loss terms: uses a
    single relative weight (sigmoid-constrained), which is more stable
    than two independent Scale nodes.
    """

    def __init__(self, init_alpha: float = 0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(init_alpha))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.alpha)
        return w * a + (1 - w) * b


class Concat(nn.Module):
    """Concatenate two tensors along the last dimension.

    Useful for combining different feature streams before a linear layer.
    """

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat([a, b], dim=-1)


class Scale(nn.Module):
    """Learnable scalar scaling: output = scale * input.

    Useful for controlling the magnitude of a residual branch or
    auxiliary signal before adding it to the main stream. Note: to
    balance two loss terms, prefer WeightedAdd over Scale+Add — it
    has one degree of freedom and avoids scale drift.
    """

    def __init__(self, init_scale: float = 1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(init_scale))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.scale * input


class MLP(nn.Module):
    """Two-layer MLP with configurable activation and optional dropout.

    A general-purpose nonlinear transform. Can be used as a predictor
    head, feature transform, or value estimator.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()
        act = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}
        act_cls = act.get(activation, nn.ReLU)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            act_cls(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.net(input)


class StateExtractor(nn.Module):
    """Extract specific feature indices from the state tensor.

    Useful for isolating budget/time features (indices 0-1) or market
    stats (indices 4-11) from the 16-dim state for specialized processing.
    """

    def __init__(self, start_idx: int, end_idx: int):
        super().__init__()
        self.start_idx = start_idx
        self.end_idx = end_idx

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return states[..., self.start_idx : self.end_idx]

