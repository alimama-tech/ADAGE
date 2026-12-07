## AuctionNet Action Space Constraints

### Action Semantics
- The model outputs `alpha` (a scalar offset per timestep).
- Final bid = `(1 + alpha) * pValue` for each impression opportunity.
- `alpha = 0` means bidding exactly at pValue.
- `alpha > 0` means overbidding; `alpha < 0` means underbidding.

### Valid Range Constraint
- `alpha` MUST be > -1.0; otherwise `bid = (1 + alpha) * pValue` becomes zero or negative,
  the agent wins NO auctions, and conversions collapse to 0.
- At evaluation time, alpha is clipped below at -0.9. The upper bound is
  `alpha_clip_max` from the active configuration: 10.0 by default, or no upper
  bound when the sparse configuration sets it to `null`.
- If your architecture produces unbounded outputs, consider bounding the action range
  (e.g., `action_tanh=True` with scaling).

### Evaluation Environment
- The supplied configurations evaluate one budget rate, `budget_rate=1.0`.
- The objective is mean CPA-penalized Score(beta=2) plus mean conversions.
- `ExceedRate` is an auxiliary metric; lower is better.
- The state vector (dim=16) includes `budget_left` (remaining budget ratio) and `time_left`.
- Reward/RTG normalization and inference return come from the active configuration:
  standard uses `scale=10000`, sparse uses `scale=3000`, and both use
  `target_return=2.0`. Preserve these task settings.
- The DT model predicts alpha autoregressively using (RTG, state, action) context.
