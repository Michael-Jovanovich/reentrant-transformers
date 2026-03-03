# Reentrant Transformer Architecture

## Overview

A modernized multi-pass transformer where forward, retro, and correction passes **re-enter** the same shared blocks. Inherits the core V7.3 bidirectional concept — forward predicts, retro validates, correction refines — but rebuilds the transformer backbone with modern primitives.

## Model Dimensions

| Parameter | V7.3 (old) | Reentrant | Notes |
|-----------|-----------|-----------|-------|
| `embed_dim` | 1568 | **1536** | Divisible by 12, 128, etc. |
| `n_heads` | 14 | **12** | 12 query heads |
| `head_dim` | 112 | **128** | Standard (Llama, OLMo 3) |
| `n_kv_heads` | 14 (MHA) | **4** (GQA 3:1) | 3 query heads per KV head |
| `n_blocks` | 42 | **48** | More depth, ~1.52B total (untied output) |
| `mlp_intermediate` | 6272 (4x) | **4096** | 8/3 * 1536, exact |
| `seq_length` | 1024 | **1024** (start) | Extensible via YaRN later |
| `vocab_size` | 100277 | 100277 | tiktoken cl100k_base |
| `rope_theta` | N/A | **500000** | OLMo 3 standard |
| `sliding_window` | N/A | **512** | TBD, start conservative |
| `swa_pattern` | N/A | **3:1** | 3 sliding + 1 full |
| `n_state_vecs` | 42 | **42** | Continuous state tokens |

### Parameter Estimate

| Component | Params |
|-----------|--------|
| Token embedding | 153.6M (100277 * 1536) |
| Per block — Attention (GQA) | ~6.3M (Q: 1536², K+V: 1536*512 each, O: 1536²) |
| Per block — QK-Norm | ~3K (2 * 1536) |
| Per block — Post-norms | ~6K (2 * 1536) |
| Per block — SwiGLU FFN | ~18.9M (3 * 1536 * 4096) |
| Per block total | ~25.2M |
| 48 blocks | ~1,210M |
| Output head (untied) | 153.6M (100277 * 1536) |
| State attn pooling (fwd + retro) | ~0.26M |
| Correction cross-attention | ~9.8M |
| Error gate | ~0.6M |
| Direction embeddings | ~9.2K |
| **Total** | **~1.52B** |

Slightly larger than V7.3's 1.42B due to untied output head (+154M). 48 blocks provide more depth for the three-pass reentry.

---

## Component Specifications

### 1. SwiGLU FFN

Replaces GELU FFN. Three weight matrices, SiLU gating.

```
SwiGLU(x) = (SiLU(W_gate @ x) * (W_up @ x)) @ W_down

W_gate: [embed_dim, intermediate]  = [1536, 4096]
W_up:   [embed_dim, intermediate]  = [1536, 4096]
W_down: [intermediate, embed_dim]  = [4096, 1536]
```

No bias on any projection (following OLMo 3 / Llama convention).

**Init**: Normal(0, 0.02) for W_gate and W_up. GPT-2 scaled init for W_down: Normal(0, 0.02 / sqrt(2 * n_blocks)).

### 2. GQA (Grouped Query Attention)

12 query heads, 4 KV heads. Each KV head serves 3 query heads.

```
Q: [B, T, 12, 128]  via Linear(1536, 1536)
K: [B, T, 4, 128]   via Linear(1536, 512)
V: [B, T, 4, 128]   via Linear(1536, 512)

# Expand KV to match Q head count
K: repeat_interleave(3, dim=2) -> [B, T, 12, 128]
V: repeat_interleave(3, dim=2) -> [B, T, 12, 128]
```

No bias on Q/K/V/O projections.

### 3. RoPE (Rotary Position Embeddings)

Applied inside attention to Q and K tensors after projection, before attention computation.

**Standard formulation**: Split each head dim into pairs, apply rotation by position-dependent angle:
```
theta_i = rope_theta^(-2i/head_dim)  for i in [0, head_dim/2)
cos/sin tables: precomputed for max_seq_length positions
```

**Retro pass handling** — CRITICAL CHANGE from V7.3:
- V7.3 uses a flip trick (reverse sequence, apply causal mask, flip back) for anti-causal attention
- With RoPE, flipping changes relative positions — the trick breaks
- **Solution**: Explicit anti-causal attention mask, no flipping. Pass reversed position IDs to RoPE for retro (position T-1-i instead of i), so relative distances are preserved but attention direction is reversed.
- Alternative: use the same position IDs for retro as forward (positions encode absolute location, anti-causal mask handles directionality). This preserves the semantic meaning of "position 5 attends to positions 5..T-1".

**Correction pass state token prefix handling**:
- Correction prepends 84 state vectors (42 fwd + 42 retro) before T tokens
- State tokens: NO RoPE applied (they don't have sequential positions). Keep additive learned positional embeddings (`state_pos_embed`, `retro_state_pos_embed`) to differentiate slots.
- Actual tokens: RoPE applied with position IDs 0..T-1 (not 84..83+T)
- This requires masking RoPE application: only rotate Q/K for positions corresponding to actual tokens, leave state token Q/K unrotated.

**CorrectionCrossAttention**: Apply RoPE to both query (correction hidden, positions 0..T-1) and key (fwd+retro hidden, positions 0..T-1 repeated twice). The forward and retro hidden states represent the same positions, so use the same position IDs for both halves of the context. Optionally accepts `query_context` [B,K,C] and `query_positions` [B,K] — agentic queries projected through same K/V projections with per-batch RoPE, appended to KV with globally-visible mask. Falls back to FlexAttention fast path when no queries.

### 4. Sliding Window Attention

Per-layer configuration following OLMo 3's 3:1 pattern.

**Layer types** (48 blocks):
```
48 = 12 groups of 4. Clean pattern:
```
blocks 0-2: SW, 3: Full, 4-6: SW, 7: Full, ..., 44-46: SW, 47: Full
= 36 SW + 12 Full
```

**Per-pass behavior**:
- **Forward**: SW layers get causal + window mask. Full layers get causal mask.
- **Retro**: SW layers get anti-causal + window mask. Full layers get anti-causal mask.
- **Correction**: SW layers get causal + window mask, full layers get causal mask. State token prefix is read-only (tokens see state vecs, state vecs don't see tokens). See Pass 3 masking table.

**RoPE interaction**: SW layers use base RoPE (window < rope context). Full layers use base RoPE initially, YaRN-scaled RoPE if/when extending beyond trained context length.

### 5. Block Structure (Config Toggle)

Two modes controlled by `config.parallel_blocks`:

**Sequential (default)** — OLMo 3 style:
```
# Post-norm + QK-norm
attn_out = self_attn(x, qk_norm=True)
attn_out = post_attn_norm(attn_out)
x = x + attn_out

ffn_out = swiglu_ffn(x)
ffn_out = post_ffn_norm(ffn_out)
x = x + ffn_out
```

**Parallel** — PaLM style with post-norm + QK-norm:
```
# Single shared input, parallel computation
normed = pre_norm(x)
attn_out = self_attn(normed, qk_norm=True)
ffn_out = swiglu_ffn(normed)
combined = post_norm(attn_out + ffn_out)
x = x + combined
```

**QK-Norm** (both modes): RMSNorm applied to Q and K after projection, before RoPE. Prevents attention logit explosion in bf16/fp16.

**Post-norm** (both modes): RMSNorm on the output of each sub-layer (or combined output in parallel mode), before adding to residual.

### 6. NOPE (Future — Bottom Priority)

Requires RoPE already in place. Approach: remove RoPE from select layers (NoPE layers) while keeping it on others. The "RoPE to NoPE and Back Again" pattern.

**Incompatible with correction unless RoPE exists in attention** — bidirectional attention with no positional signal = position-agnostic model. Only viable as a per-layer option with RoPE on most layers.

---

## Three-Pass Architecture (Inherited from V7.3)

### Pass 1: Forward (Causal)
```
input = token_embed(X)    [no direction embedding — forward is neutral]
       + RoPE in attention
for block in blocks:
    x = block(x, direction=FORWARD, mask=causal/sw_causal)
fwd_hidden = x                          # save for correction cross-attn + gate
fwd_state_vecs = attn_pool(x, fwd_queries)  # [B, 42, C]
fwd_logits = output(final_norm(x))
```

### Pass 2: Retro (Anti-Causal)
```
input = token_embed(X).detach()         [frozen embedding gradient]
       + direction_embed[RETRO]
       + RoPE in attention (same position IDs as forward)
for block in blocks:
    x = block(x, direction=RETRO, mask=anti_causal/sw_anti_causal)
retro_hidden = x.detach()               # save for correction cross-attn
retro_state_vecs = attn_pool(x, retro_queries)  # [B, 42, C]
retro_logits = output(final_norm(x))
```

### Pass 3: Correction (Causal + Cross-Pass Context)

Correction uses **causal** token self-attention to prevent ground-truth leakage.
Bidirectional context enters through two channels: (1) read-only state vectors
from forward/retro passes, and (2) causal cross-attention to fwd/retro hidden states.

**Self-attention masking scheme**:
| From → To | State vecs | Tokens |
|-----------|-----------|--------|
| **State vecs** | Bidirectional | **BLOCKED** |
| **Tokens** | Full access | Causal |

- State vectors interact freely with each other (fwd ↔ retro synthesis) but cannot
  see tokens (prevents relay leak where state vecs absorb future tokens and pass
  them to earlier positions).
- Tokens read state vectors at every layer (increasingly refined cross-pass summaries)
  and attend causally to other tokens (no future ground-truth access).

**Cross-attention masking**: Causal — query position `i` attends to `fwd_hidden[0..i]`
and `retro_hidden[0..i]` only. Prevents future token leakage through the residual
stream of fwd/retro hidden states. `retro_hidden[0]` (full anti-causal context) is
always accessible; lower-index retro positions carry the most context.

```
input = [fwd_state_vecs + state_pos_embed ;
         retro_state_vecs + retro_state_pos_embed ;
         token_embed(X).detach() + direction_embed[CORRECTION]
           + iteration_embed[idx]]                                 # [B, 84+T, C]
       + RoPE in attention (tokens only, positions 0..T-1)
corr_intermediates = []
for block in blocks:
    x = block(x, direction=CORRECTION, mask=causal_with_read_only_state_prefix)
    if block in cross_attn_depths:
        x_tokens = shared_cross_attn(x_tokens, fwd_inter[depth], retro_inter[depth])
        corr_intermediates.append(x_tokens.detach())
corr_hidden = x[:, 84:, :]             # token positions only
# Final cross-attention: fwd + retro hidden + optional agentic queries
# Queries appended to KV with global visibility: [causal|causal|global]
kv = cat([fwd_hidden, retro_hidden, query_context])  # [B, 2T+K, C]
corr_hidden = corr_cross_attn(corr_hidden, kv, mask=[causal|causal|global])
return corr_hidden, corr_intermediates
```

### Error Predictor
```
err_logits = error_predictor(hidden.detach())   # [B, T, 1]
err_target = (argmax != target).float()
err_loss = BCE(err_logits, err_target)
```
Trained per phase: on fwd_hidden (after fwd), on corr_hidden (after correction),
and on each iteration's refined_hidden. Drives early-halt and error position selection.

### Agentic Query Head
```
AgenticQueryHead: 4-head cross-attention at error positions into prior context.
  q = gather(hidden, error_indices)             # [B, K, C] at error positions
  kv = cat(fwd_hidden, retro_hidden)            # [B, 2T, C] with causal mask
  query_context = cross_attn(q, kv)             # [B, K, C] curated error info
```
Called per phase with that phase's hidden states. Output delivered as extra KV
in final CorrectionCrossAttention (globally visible from all Q positions).
Gradients accumulate from the next phase's backward pass.

### Backward Phases (3-phase + iterative)
```
Phase 1: fwd_loss.backward()                      # frees forward block graph
         → generate fwd_queries (ON GRAPH for phase 3)
Phase 2: retro_loss.backward()                    # frees retro block graph
         → generate retro_queries (ON GRAPH for phase 3)
Phase 3: (corr_loss + err_pred_loss + corr_err_loss).backward()
                                                   # frees correction + query graphs
         → retro boost on correction-improved positions
         → fresh retro_pass(corr_preds) [no_grad]
         → generate corr_queries (ON GRAPH for iter1)
Iter N:  (round_loss + round_err_loss).backward()  # frees round + prev_queries graphs
         → fresh retro_pass(round_preds) [no_grad]
         → retro boost on positions flipped correct this round
         → generate round_queries (ON GRAPH for iter N+1)
```

### Rich Iterative Chain with Agentic Queries + Full Dual-Context

Every refinement round is structurally identical: fresh retro provides anti-causal
intermediates at all 6 interleaved depths, agentic queries target error positions,
and the correction pass receives full dual-context.

```
Round 0 (Correction):
  fwd_hidden, fwd_inter[6]   = forward_pass(tokens)
  retro_hidden, retro_inter[6] = retro_pass(fwd_preds)
  fwd_queries  = agentic_query(fwd_hidden,   error_pos, fwd_ctx)
  retro_queries = agentic_query(retro_hidden, error_pos, fwd+retro_ctx)

  corr_hidden, corr_inter[6] = correction_pass(
      tokens,
      fwd_inter + retro_inter,        # interleaved cross-attn at 6 depths
      fwd_hidden + retro_hidden,       # final cross-attn (dual)
      queries=cat(fwd_q, retro_q),     # query delivery via final cross-attn KV
  )
  >>> FREE fwd_hidden, fwd_inter, retro_inter, fwd/retro queries <<<
  >>> retro boost on improved positions, then free retro_hidden <<<

  corr_retro = retro_pass(corr_preds)           # fresh retro [no_grad]
  corr_queries = agentic_query(corr_hidden, corr_retro, error_pos)

Round N (Iteration N):
  correction_pass(
      prev_preds,                                # predictions as input
      prev_inter + prev_retro_inter,             # dual interleaved cross-attn
      prev_hidden + prev_retro_hidden,           # dual final cross-attn
      queries=cat(prev_q, prev_retro_q),         # agentic query delivery
  )
  >>> backward (frees round graph + prev_queries graph) <<<
  >>> fresh retro_pass(round_preds) [no_grad] <<<
  >>> retro boost on positions flipped correct this round <<<
  >>> generate round_queries (ON GRAPH for next round) <<<
  >>> FREE prev round data <<<
```

**Key properties**:
- Full dual-context every round (6 interleaved depths + final cross-attn)
- Fresh anti-causal retro intermediates per round (not reused from initial retro)
- Agentic queries regenerated per round from latest error positions
- Retro boost trains retro_update on positions flipped wrong→correct per round
- Progressive freeing: ~530MB peak per round, stable across all rounds
- Each round's agentic_query params get gradients from the NEXT round's backward

---

## File Plan

```
reentrant_transformers/
├── ARCHITECTURE.md          # This document
├── model.py                 # ReentrantTransformer — full model
├── config.py                # ReentrantConfig dataclass
├── train_pile.py            # Training script (3-phase backward, 8-bit optimizer, MTP)
└── monitor.py               # Training monitor GUI + JSON logger
```

---

## Migration Notes

### What transfers from V7.3
- Three-pass design (forward/retro/correction)
- Continuous state vectors via attention pooling (42 queries each)
- CorrectionCrossAttention module
- ErrorGate module
- Direction embedding scheme (forward=neutral, retro+correction=additive)
- Three-phase backward (fwd → retro → corr+gate)
- Retro loss masking (train only where forward was correct)
- MTP (multi-token prediction) heads
- All training loop optimizations (gc.disable, .item() before .backward(), etc.)

### What changes
- MHA → GQA (smaller K/V projections)
- Learned pos_embed → RoPE (inside attention)
- GELU FFN → SwiGLU (3 matrices)
- Pre-norm → Post-norm + QK-norm
- Full attention all layers → Sliding window 3:1 pattern
- Sequential blocks → Config toggle (sequential/parallel)
- Retro flip trick → Explicit anti-causal mask
- Correction: hybrid positional encoding (RoPE for tokens, learned for state prefix)

### Weight transfer
No direct weight transfer from V7.3 — too many structural changes (proj shapes, FFN shapes, norm placement). Fresh training from scratch.

---

## Decided

- **Scale**: 1536 embed_dim, 48 blocks → ~1.52B params (untied output head)
- **Weight tying**: No — separate output head (153.6M extra params)
- **Dropout**: Zero everywhere (modern standard, rely on data scale)
- **Sliding window size**: 512 (half seq_length, conservative start)
- **RoPE for retro**: Same position IDs as forward (anti-causal mask handles directionality)
- **Correction state token ordering**: [fwd_states; retro_states; tokens] — state prefix is read-only
- **Block mode**: Sequential (Peri-LN). Parallel tested at step ~2900, showed ~1% speed gain — not worth quality tradeoff.
- **Batch size**: 4, accumulate 32 (effective 128). ~20.5GB peak on 32GB RTX 5090.
- **Optimizer**: 8-bit AdamW (bitsandbytes). Native uint8 save/load preserves quantization.
- **Backward**: 3-phase + iterative. Each iteration has its own loss backward + retro boost backward.
- **Iterative refinement**: Rich iterative chain — every round gets fresh retro (no_grad), agentic queries at error positions, full dual-context (6 interleaved + final cross-attn), per-round retro boost on improved positions. ~530MB peak per round, ~150ms retro + ~300ms correction per round.
- **correction_pass**: Returns `(hidden, intermediates)` tuple. Intermediates captured at cross-attn depths for next round's dual-context.
