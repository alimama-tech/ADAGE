"""Interleave operator for Decision Transformer blueprint graphs.

InterleaveEmbeddings takes three pre-encoded embedding streams (states,
actions, returns-to-go), interleaves them into a single causal sequence,
and applies LayerNorm.

This operator makes the "combining" step explicit in the blueprint graph,
so that the LLM sees a clear data-flow:

    StateEncoder  ──┐
    ActionEncoder ──┤ InterleaveEmbeddings ──► TransformerCore
    RTGEncoder    ──┘

instead of the misleading pattern where TransformerCore magically accepts
three independent streams.

The output is a single tensor of shape (B, 3*T, embed_dim) — the
interleaved and LayerNorm'd sequence.  The downstream TransformerCore
handles attention-mask expansion internally.

Usage in blueprint:
    class_path: "lib.modules.dt.dt_interleave.InterleaveEmbeddings"
"""

import torch
import torch.nn as nn


class InterleaveEmbeddings(nn.Module):
    """Interleave three embedding streams into (B, 3*T, embed_dim) — sequence length TRIPLES.

    Takes (RTG, State, Action) embeddings of shape (B, T, D) each,
    interleaves them into [RTG_1, S_1, A_1, RTG_2, S_2, A_2, ...],
    and applies LayerNorm.  The output length is 3*T, so ALL downstream
    nodes (attention_mask, timesteps, positional encoding) must also
    operate on length 3*T, not the original T.

    Returns a single tensor so that the LLM can freely insert
    additional operations (e.g., Add, Scale) between this node and
    TransformerCore without worrying about multi-output handling.

    Args:
        embed_dim: Embedding dimension (must match encoder outputs).
    """

    N_STREAMS = 3  # RTG, state, action

    def __init__(self, embed_dim: int = 64):
        super().__init__()
        self.embed_dim = embed_dim
        self.embed_ln = nn.LayerNorm(embed_dim)

    def forward(
        self,
        state_embeddings: torch.Tensor,
        action_embeddings: torch.Tensor,
        rtg_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Interleave embedding streams into a single sequence.

        Args:
            state_embeddings: Encoded states (B, T, embed_dim).
            action_embeddings: Encoded actions (B, T, embed_dim).
            rtg_embeddings: Encoded returns-to-go (B, T, embed_dim).

        Returns:
            LayerNorm'd interleaved embeddings (B, 3*T, embed_dim).
        """
        batch_size, seq_length = state_embeddings.shape[:2]

        # Interleave: [RTG_1, S_1, A_1, RTG_2, S_2, A_2, ...]
        stacked = torch.stack(
            (rtg_embeddings, state_embeddings, action_embeddings), dim=1
        )  # (B, 3, T, D)
        stacked = stacked.permute(0, 2, 1, 3).reshape(
            batch_size, self.N_STREAMS * seq_length, self.embed_dim
        )
        return self.embed_ln(stacked)
