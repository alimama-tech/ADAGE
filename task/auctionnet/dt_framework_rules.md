## DT (Decision Transformer) Specific Rules

### Data Input Shapes (CRITICAL — read before designing any new node)

All data inputs are provided by the training loop. Their shapes at runtime are `(B, T, ...)` where B=batch_size, T=context_length (default 20).

| Input Name | Shape | Dtype | Notes |
|------------|-------|-------|-------|
| `states` | `(B, T, 16)` | float32 | State features (state_dim=16) |
| `actions` | `(B, T, 1)` | float32 | Scalar alpha per timestep |
| `rewards` | **`(B, T, 1)`** | float32 | 3D — same layout as `actions` and `returns_to_go` |
| `dones` | **`(B, T)`** | int64 | ⚠️ **2D** — 0/1 terminal flag, NOT `(B, T, 1)` |
| `returns_to_go` | `(B, T, 1)` | float32 | Normalized cumulative future reward |
| `timesteps` | **`(B, T)`** | int64 | ⚠️ **2D integer** — NOT `(B, T, 1)` |
| `attention_mask` | **`(B, T)`** | float32 | ⚠️ **2D** — 1.0 for valid, 0.0 for pad |
| `expanded_attention_mask` | `(B, 3T)` | float32 | Pre-expanded for interleaved sequences |

**⚠️ CRITICAL DIMENSION RULES:**
- `rewards` is 3D `(B, T, 1)` — same as `actions` and `returns_to_go`. When combining with 2D tensors like `dones` or `attention_mask`, you must `.unsqueeze(-1)` the 2D tensor or `.squeeze(-1)` rewards first.
- `dones` is 2D `(B, T)` — if you need `(B, T, 1)`, use `.unsqueeze(-1)` or a Squeeze/Unsqueeze node.
- `timesteps` and `attention_mask` are 2D `(B, T)`.
- When computing TD targets like `rewards + gamma * (1 - dones) * next_v`, make sure all operands have the same number of dimensions. Use `.squeeze(-1)` on `rewards` or `.unsqueeze(-1)` on `dones`/`next_v` to align shapes.

### InterleaveEmbeddings → 3T Sequence
- `InterleaveEmbeddings` interleaves embeddings in (RTG, state, action) order:
  `(B, T, embed) → (B, 3T, embed)`
- The built-in `TransformerCore` processes the 3T sequence, then extracts state-token positions internally. Its output is `(B, T, embed)`; `ActionHead` preserves this T-length sequence.
- Do not add `EveryNth` after the built-in core. If a **custom** core returns all 3T tokens, extract the appropriate T positions before predicting actions (for example with `EveryNth`, using the custom operator's token order).

### TransformerCore num_streams Parameter
- `TransformerCore` has `num_streams` init_arg (default=3)
- When using `InterleaveEmbeddings` upstream → keep default `num_streams=3`
- When replacing InterleaveEmbeddings with Concat/MLP (sequence is `(B, T, embed)`)
  → **MUST set `num_streams=1`**, otherwise reshape crashes
- Error symptom: "sequence length N is not divisible by num_streams=3"

### attention_mask Handling (CRITICAL)
- `attention_mask` has shape `(B, T)` — it is NOT pre-expanded.
- `expanded_attention_mask` has shape `(B, 3T)` — it IS pre-expanded for interleaved sequences.
- `TransformerCore` (the built-in operator) automatically expands `attention_mask` internally when `num_streams=3`.
- **If you write a custom transformer operator** that processes a `(B, 3T, embed)` interleaved sequence, use `expanded_attention_mask` as the mask input instead of `attention_mask`. This avoids the need to manually expand the mask.
- Do NOT pass raw `attention_mask (B, T)` to any layer that expects `(B, 3T)` — use `expanded_attention_mask` instead.

### MaskedMSELoss Dimension Rules
- `MaskedMSELoss` computes masked loss: `predictions`, `targets`, and `mask` must all share the same batch and sequence dimensions.
- Built-in `TransformerCore` → `ActionHead` produces `(B, T, D)` predictions: use raw `attention_mask (B, T)` and T-length action targets.
- If a custom core produces 3T-length predictions, extract T positions before comparing with T-length targets, or explicitly align both the targets and the mask to 3T. A 3T mask alone does not align T-length targets.
- Shape mismatch between predictions and mask is the most common AuctionNet failure.

### Common Failure Patterns

#### Pattern: Custom transformer + raw attention_mask
- **Cause**: Custom MoE/Film transformer receives `attention_mask (B, T)` but internal layers expect `(B, 3T)`
- **Symptom**: `key_padding_mask shape (B, 3T) but got (B, T)`
- **Fix**: Either use `TransformerCore` (which auto-expands) or expand mask in your custom operator

#### Pattern: Removing InterleaveEmbeddings without setting num_streams
- **Cause**: LLM replaces interleaving with Concat/MLP but forgets num_streams=1
- **Symptom**: TransformerCore reshape crash
- **Fix**: Set `"num_streams": 1` in TransformerCore's init_args

#### Pattern: Node self-reference
- **Cause**: A node's input source references its own name (e.g., node `foo` has input `bar: "foo"`)
- **Symptom**: Circular dependency or "input not available" error
- **Fix**: Input sources must reference OTHER nodes or data inputs, never the node itself

#### Pattern: class_path vs actual class name mismatch
- **Cause**: Blueprint declares `generated_lib.foo.FooBar` but the Python file only defines `Foo`
- **Symptom**: "does not have class 'FooBar'. Available: ['Foo', ...]"
- **Fix**: The class name in `class_path` must EXACTLY match the class defined in the generated code
