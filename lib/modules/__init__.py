"""Built-in computation graph operator modules.

Each algorithm paradigm has its own sub-package:

  dt/   — Decision Transformer modules
    - dt_encoder: StateEncoder, ActionEncoder, RTGEncoder
    - dt_core:    TransformerCore (causal interleave attention)
    - dt_head:    ActionHead
    - dt_interleave: InterleaveEmbeddings

Shared modules (all paradigms):
  - ops:    Identity, Add, Concat, MLP, Scale, StateExtractor, etc.
  - losses: MaskedMSELoss
"""
