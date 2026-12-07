"""Loss modules for blueprint graph computation.

Provides loss computation as graph nodes so the LLM can freely design
and evolve loss functions as part of the algorithm blueprint.

Usage in blueprint:
    class_path: "lib.modules.losses.MaskedMSELoss"
    init_args: {}
    inputs:
      predictions: "predicted_actions"
      targets: "actions"
      mask: "attention_mask"
"""

import torch
import torch.nn as nn


class MaskedMSELoss(nn.Module):
    """Compute MSE loss over valid (masked) positions only.

    Flattens predictions and targets along the batch and time dimensions,
    selects only positions where mask > 0, and returns the mean squared
    error over those positions.

    Args:
        None — this module has no learnable parameters.
    """

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked MSE loss.

        Args:
            predictions: Predicted values (B, T, D).
            targets: Ground-truth values (B, T, D).
            mask: Validity mask (B, T), 1 = valid, 0 = padding.

        Returns:
            Scalar MSE loss over valid positions.
        """
        # Shape diagnostic — purpose-limited: only catch the case where
        # the existing implementation would otherwise raise a *cryptic*
        # PyTorch boolean-indexing error ("shape of the mask [N] does
        # not match the indexed tensor [M, D]").  In that exact case,
        # surface a framework-level error message that names the contract
        # and the observed shapes so the fix-loop can act on it directly.
        #
        # We deliberately do NOT validate predictions.shape == targets.shape:
        # the original implementation accepts any pair whose reshape to
        # (-1, D) is mutually broadcast-compatible, and rejecting more
        # patterns than that would shrink the design space the LLM is
        # free to explore.
        feature_dim = predictions.shape[-1]
        leading = predictions.numel() // feature_dim if feature_dim > 0 else 0
        if leading != mask.numel():
            raise ValueError(
                f"MaskedMSELoss shape contract: predictions=(B, T, D), "
                f"mask=(B, T). The product of leading dims of predictions "
                f"must equal mask.numel(). Got "
                f"predictions={tuple(predictions.shape)} "
                f"(leading={leading}, D={feature_dim}), "
                f"mask={tuple(mask.shape)} (numel={mask.numel()}). "
                f"Common cause: the upstream node reduced or aggregated "
                f"the (B, T) dimension before reaching this loss."
            )
        predictions_flat = predictions.reshape(-1, feature_dim)[mask.reshape(-1) > 0]
        targets_flat = targets.reshape(-1, feature_dim)[mask.reshape(-1) > 0]
        return torch.mean((predictions_flat - targets_flat) ** 2)
