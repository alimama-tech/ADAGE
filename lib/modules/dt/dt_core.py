"""Modular Transformer core for Decision Transformer blueprint graphs.

TransformerCore receives a single pre-interleaved causal sequence and
processes it through a stack of Transformer blocks, then extracts the
state-position outputs.

The interleaving of (RTG, State, Action) embedding streams is handled
by a separate InterleaveEmbeddings operator so that the data-flow is
explicit in the blueprint graph.

This exposes the transformer's hidden representation as a reusable
intermediate output that the LLM can route to different downstream heads
(action prediction, value estimation, auxiliary losses, etc.).

Usage in blueprint:
    class_path: "lib.modules.dt.dt_core.TransformerCore"
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CausalSelfAttention(nn.Module):
    """Causal self-attention with pre-computed triangular mask."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        max_seq_len: int,
        attn_dropout: float,
        resid_dropout: float,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.key = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.resid_drop = nn.Dropout(resid_dropout)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(max_seq_len, max_seq_len)).view(
                1, 1, max_seq_len, max_seq_len
            ),
        )
        self.register_buffer("masked_bias", torch.tensor(-1e4))
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.n_head = num_heads

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        head_dim = C // self.n_head
        k = self.key(x).view(B, T, self.n_head, head_dim).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, head_dim).transpose(1, 2)

        mask_2d = mask.view(B, -1)[:, None, None, :]
        mask_bias = (1.0 - mask_2d) * -10000.0

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = torch.where(
            self.bias[:, :, :T, :T].bool(),
            att,
            self.masked_bias.to(att.dtype),
        )
        att = att + mask_bias
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class _Block(nn.Module):
    """Transformer block: LayerNorm → Attention → LayerNorm → MLP."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_dim: int,
        max_seq_len: int,
        attn_dropout: float,
        resid_dropout: float,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.attn = _CausalSelfAttention(
            embed_dim, num_heads, max_seq_len, attn_dropout, resid_dropout
        )
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(resid_dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.mlp(self.ln2(x))
        return x


class TransformerCore(nn.Module):
    """Causal Transformer that processes a pre-interleaved sequence.

    Receives a single interleaved causal sequence of shape
    (B, 3*T, embed_dim) — already arranged as
    [RTG_1, S_1, A_1, RTG_2, S_2, A_2, ...] by an upstream
    InterleaveEmbeddings operator — and processes it through a stack
    of Transformer blocks.

    After processing, extracts the state-position hidden representations
    (index 1 in each [RTG, S, A] triplet) and returns them.

    The output can be routed to any downstream head (action prediction,
    value estimation, etc.).

    Args:
        embed_dim: Transformer hidden dimension (e.g., 64).
        num_layers: Number of Transformer blocks (e.g., 3).
        num_heads: Number of attention heads (e.g., 1).
        mlp_dim: MLP hidden dimension inside each block (e.g., 512).
        max_seq_len: Maximum interleaved sequence length for causal mask (e.g., 1024).
        attn_dropout: Attention dropout probability.
        resid_dropout: Residual/MLP dropout probability.
        num_streams: Number of interleaved streams (default 3: RTG, state, action).
    """

    def __init__(
        self,
        embed_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 1,
        mlp_dim: int = 512,
        max_seq_len: int = 1024,
        attn_dropout: float = 0.1,
        resid_dropout: float = 0.1,
        num_streams: int = 3,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_streams = num_streams
        self.transformer = nn.ModuleList(
            [
                _Block(
                    embed_dim,
                    num_heads,
                    mlp_dim,
                    max_seq_len,
                    attn_dropout,
                    resid_dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        sequence: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Process a pre-interleaved sequence through the Transformer.

        Args:
            sequence: Interleaved embeddings (B, num_streams*T, embed_dim),
                already LayerNorm'd by the upstream InterleaveEmbeddings.
            attention_mask: Original validity mask (B, T), 1=valid, 0=padding.
                Automatically expanded to (B, num_streams*T) internally.

        Returns:
            State-position hidden representations (B, T, embed_dim).
        """
        batch_size = sequence.shape[0]
        total_length = sequence.shape[1]

        # When num_streams == 1 (non-interleaved input), skip the
        # stream-expansion and state-extraction logic entirely.
        # This allows blueprints that concatenate/project embeddings
        # into a single (B, T, embed_dim) stream to use TransformerCore
        # directly without InterleaveEmbeddings.
        if self.num_streams == 1:
            mask = attention_mask.to(sequence.dtype)
            # If mask length doesn't match sequence length, try to
            # use it as-is (custom upstream may have pre-expanded it).
            if mask.shape[1] != total_length:
                # Truncate or pad to match — but in practice this
                # shouldn't happen for well-formed blueprints.
                mask = mask[:, :total_length] if mask.shape[1] > total_length else mask
            hidden = sequence
            for block in self.transformer:
                hidden = block(hidden, mask)
            return hidden  # (B, T, embed_dim)

        seq_length = total_length // self.num_streams

        # Validate that total_length is divisible by num_streams
        if total_length % self.num_streams != 0:
            raise ValueError(
                f"TransformerCore: sequence length {total_length} is not "
                f"divisible by num_streams={self.num_streams}. "
                f"If you are NOT using InterleaveEmbeddings, set "
                f"num_streams=1 in TransformerCore's init_args. "
                f"If you ARE using InterleaveEmbeddings with "
                f"{self.num_streams} streams, ensure the upstream "
                f"sequence has length {self.num_streams}*T."
            )

        # Expand mask from (B, T) to (B, num_streams*T) to match interleaved layout
        if attention_mask.shape[1] == seq_length:
            expanded_mask = (
                attention_mask.unsqueeze(1)
                .expand(-1, self.num_streams, -1)  # (B, num_streams, T)
                .permute(0, 2, 1)                  # (B, T, num_streams)
                .reshape(batch_size, total_length)
                .to(sequence.dtype)
            )
        else:
            # Mask is already expanded (e.g., by a custom upstream node)
            expanded_mask = attention_mask.to(sequence.dtype)

        # Process through Transformer blocks
        hidden = sequence
        for block in self.transformer:
            hidden = block(hidden, expanded_mask)

        # Extract state-position outputs (index 1 in each [RTG, S, A] triplet)
        hidden = hidden.reshape(
            batch_size, seq_length, self.num_streams, self.embed_dim
        )
        return hidden[:, :, 1, :]  # (B, T, embed_dim)
