"""Reentrant Transformer — modernized multi-pass architecture.

All three passes (forward, retro, correction) re-enter the same shared blocks.
Inherits the V7.3 bidirectional concept — forward predicts, retro validates,
correction refines — but rebuilds the backbone with modern primitives:
  GQA, RoPE, SwiGLU, sliding window attention, post-norm + QK-norm.

Key design principles (inherited from V7.3):
  - All passes start from token embeddings, never from hidden states
  - Forward is direction-neutral (no direction embedding added)
  - Embedding table gradient: forward only (retro/correction detach)
  - Block weight gradient: all three passes (aligned input distribution)
  - Three-phase backward: (1) fwd_loss, (2) retro_loss, (3) corr+err_pred

New in Reentrant:
  - RoPE replaces learned pos_embed (inside attention, per-pass position handling)
  - GQA replaces MHA (4 KV heads, 12 Q heads, 3:1 ratio)
  - SwiGLU replaces GELU FFN (3 matrices, SiLU gating)
  - Sliding window 3:1 pattern (36 SW + 12 Full for 48 blocks)
  - Peri-LN (pre+post norm) + QK-norm replaces pre-norm (OLMo 3 stability recipe)
  - Sequential/parallel block toggle
  - Explicit anti-causal mask for retro (flip trick breaks with RoPE)
  - Hybrid positional encoding for correction (RoPE for tokens, learned for state prefix)
"""
import collections
import functools
import math
import random
from enum import IntEnum
from typing import NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Selective Activation Checkpointing (SAC): save matmul outputs, recompute the rest.
# Eliminates ~90% of gradient checkpointing recomputation cost.
try:
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    _SAC_SAVE_OPS = {
        torch.ops.aten.mm.default,
        torch.ops.aten.addmm.default,
        torch.ops.aten.bmm.default,
    }

    def _sac_policy(ctx, op, *args, **kwargs):
        if op in _SAC_SAVE_OPS:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    _sac_context_fn = functools.partial(create_selective_checkpoint_contexts, _sac_policy)
    HAS_SAC = True
except ImportError:
    HAS_SAC = False
    _sac_context_fn = None

# FlexAttention for efficient cross-attention (PyTorch 2.5+)
# flex_attention is only called in CorrectionCrossAttention, which is never
# inside checkpoint(), so pre-compiling is safe and avoids the unfused fallback.
try:
    from torch.nn.attention.flex_attention import (
        flex_attention as _flex_attention_raw,
        create_block_mask,
    )
    flex_attention = torch.compile(_flex_attention_raw, dynamic=True)
    HAS_FLEX_ATTENTION = True
except ImportError:
    HAS_FLEX_ATTENTION = False

from .config import ReentrantConfig


# ---------------------------------------------------------------------------
# Direction enum
# ---------------------------------------------------------------------------

class Direction(IntEnum):
    FORWARD = 0
    RETRODICTION = 1
    CORRECTION = 2


# ---------------------------------------------------------------------------
# Output types
# ---------------------------------------------------------------------------

class ForwardOutput(NamedTuple):
    logits: torch.Tensor            # [B, T, V]
    hidden: torch.Tensor            # [B, T, C] pre-ln_f hidden (ON GRAPH — for chunked CE)
    state_vecs: torch.Tensor        # [B, n_state_vecs, C]
    intermediates: Optional[list[torch.Tensor]] = None  # detached per-block hidden for interleaved cross-attn


class RetroOutput(NamedTuple):
    logits: torch.Tensor            # [B, T, V]
    state_vecs: torch.Tensor        # [B, n_state_vecs, C]
    hidden: torch.Tensor            # [B, T, C] pre-ln_f hidden, detached
    intermediates: Optional[list[torch.Tensor]] = None  # detached per-block hidden for interleaved cross-attn
    hidden_graph: Optional[torch.Tensor] = None  # [B, T, C] pre-ln_f hidden ON GRAPH (for chunked CE)


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------

class RotaryPositionEmbedding(nn.Module):
    """Rotary Position Embeddings (RoPE).

    Precomputes cos/sin tables for max_seq_length. Applied to Q and K
    tensors after projection, before attention computation.

    For correction pass: state token positions get NO RoPE (they use
    learned additive embeddings). Only actual token positions are rotated.
    """

    def __init__(self, head_dim: int, max_seq_length: int = 8192, theta: float = 500_000.0):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_length = max_seq_length

        # Precompute frequency bands: theta^(-2i/d) for i in [0, d/2)
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Precompute cos/sin for all positions
        self._build_cache(max_seq_length)

    def _build_cache(self, seq_length: int) -> None:
        positions = torch.arange(seq_length, dtype=torch.float32)
        # [seq_length, head_dim/2]
        freqs = torch.outer(positions, self.inv_freq)
        # [seq_length, head_dim] — interleaved cos/sin
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to Q and K.

        Args:
            q: [B, n_heads, T, head_dim]
            k: [B, n_kv_heads, T, head_dim]
            position_ids: [T] integer position indices

        Returns:
            (q_rotated, k_rotated) with same shapes
        """
        cos = self.cos_cached[position_ids]  # [T, head_dim]
        sin = self.sin_cached[position_ids]  # [T, head_dim]
        # Broadcast: [1, 1, T, head_dim]
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

        q_rot = _apply_rotary(q, cos, sin)
        k_rot = _apply_rotary(k, cos, sin)
        return q_rot, k_rot

    def get_cos_sin(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Get cos/sin tables for given positions (for single-tensor rotation)."""
        cos = self.cos_cached[position_ids].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[position_ids].unsqueeze(0).unsqueeze(0)
        return cos, sin


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to tensor x.

    x: [B, n_heads, T, head_dim]
    cos, sin: [1, 1, T, head_dim]
    """
    d = x.shape[-1] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no bias, no mean centering)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


# ---------------------------------------------------------------------------
# SwiGLU FFN
# ---------------------------------------------------------------------------

class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network.

    SwiGLU(x) = (SiLU(W_gate @ x) * (W_up @ x)) @ W_down

    Three weight matrices, no bias (following OLMo 3 / Llama convention).
    W_down uses GPT-2 scaled init: Normal(0, 0.02 / sqrt(2 * n_blocks)).
    """

    def __init__(self, embed_dim: int, intermediate: int):
        super().__init__()
        self.w_gate = nn.Linear(embed_dim, intermediate, bias=False)
        self.w_up = nn.Linear(embed_dim, intermediate, bias=False)
        self.w_down = nn.Linear(intermediate, embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# ---------------------------------------------------------------------------
# GQA (Grouped Query Attention) with QK-Norm
# ---------------------------------------------------------------------------

class GroupedQueryAttention(nn.Module):
    """Grouped Query Attention with QK-Norm and RoPE.

    12 query heads, 4 KV heads (3:1 ratio). RMSNorm on Q and K after
    projection, before RoPE application.

    Handles three attention modes:
    - FORWARD: causal (optionally with sliding window)
    - RETRODICTION: anti-causal (explicit mask, no flip trick — RoPE breaks flipping)
    - CORRECTION: bidirectional (state prefix always visible, tokens may use sliding window)
    """

    def __init__(self, config: ReentrantConfig, layer_idx: int, rope: RotaryPositionEmbedding):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_q_per_kv = config.n_q_per_kv
        self.head_dim = config.head_dim
        self.embed_dim = config.embed_dim
        self.is_sliding = config.is_sliding_window_layer(layer_idx)
        self.window_size = config.sliding_window

        # Projections (no bias)
        self.q_proj = nn.Linear(config.embed_dim, config.n_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(config.embed_dim, config.n_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.embed_dim, config.n_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * config.head_dim, config.embed_dim, bias=False)

        # QK-Norm: RMSNorm applied to Q and K after projection, before RoPE
        self.q_norm = RMSNorm(config.head_dim)
        self.k_norm = RMSNorm(config.head_dim)

        # RoPE (shared across layers)
        self.rope = rope

    def forward(
        self,
        x: torch.Tensor,
        direction: Direction,
        position_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        n_prefix: int = 0,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, T, C]
            direction: bool is_causal flag (precomputed outside compiled boundary)
            position_ids: [T_tokens] for RoPE (length = T - n_prefix for correction)
            attn_mask: optional precomputed attention mask [1, 1, T, T]
            n_prefix: number of state token prefix positions (0 for fwd/retro, 84 for correction)

        Returns:
            output: [B, T, C]
        """
        B, T, C = x.shape
        is_causal = direction  # bool, precomputed by _run_block

        # Project Q, K, V
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)    # [B, H, T, D]
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2) # [B, KV, T, D]
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2) # [B, KV, T, D]

        # QK-Norm (applied per-head before RoPE)
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Apply RoPE — selective for correction (state prefix gets no rotation)
        if n_prefix > 0:
            # Correction: rotate only the token positions, leave state prefix untouched
            q_prefix, q_tokens = q[:, :, :n_prefix, :], q[:, :, n_prefix:, :]
            k_prefix, k_tokens = k[:, :, :n_prefix, :], k[:, :, n_prefix:, :]
            q_tokens, k_tokens = self.rope(q_tokens, k_tokens, position_ids)
            q = torch.cat([q_prefix, q_tokens], dim=2)
            k = torch.cat([k_prefix, k_tokens], dim=2)
        else:
            q, k = self.rope(q, k, position_ids)

        # Attention (native GQA — no KV head expansion needed)
        # Ensure matching dtypes (QK-norm may change q/k dtype vs v)
        v = v.to(q.dtype)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            enable_gqa=True,
        )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)


# ---------------------------------------------------------------------------
# Reentrant Block (Sequential / Parallel toggle)
# ---------------------------------------------------------------------------

class ReentrantBlock(nn.Module):
    """Single transformer block with sequential or parallel sub-layers.

    Sequential (default, OLMo 3 Peri-LN style):
        x = x + post_attn_norm(self_attn(pre_attn_norm(x)))
        x = x + post_ffn_norm(swiglu(pre_ffn_norm(x)))

    Parallel (PaLM style):
        normed = pre_norm(x)
        combined = post_norm(self_attn(normed) + swiglu(normed))
        x = x + combined
    """

    def __init__(self, config: ReentrantConfig, layer_idx: int, rope: RotaryPositionEmbedding):
        super().__init__()
        self.parallel = config.parallel_blocks

        self.attn = GroupedQueryAttention(config, layer_idx, rope)
        self.ffn = SwiGLU(config.embed_dim, config.mlp_intermediate)

        if self.parallel:
            self.pre_norm = RMSNorm(config.embed_dim)
            self.post_norm = RMSNorm(config.embed_dim)
        else:
            # Peri-LN: pre+post norm on each sub-layer (OLMo 3 stability recipe)
            self.pre_attn_norm = RMSNorm(config.embed_dim)
            self.post_attn_norm = RMSNorm(config.embed_dim)
            self.pre_ffn_norm = RMSNorm(config.embed_dim)
            self.post_ffn_norm = RMSNorm(config.embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        is_causal: bool,
        position_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        n_prefix: int = 0,
    ) -> torch.Tensor:
        if self.parallel:
            normed = self.pre_norm(x)
            attn_out = self.attn(normed, is_causal, position_ids, attn_mask, n_prefix)
            ffn_out = self.ffn(normed)
            x = x + self.post_norm(attn_out + ffn_out)
        else:
            # Peri-LN: pre-norm into sublayer, post-norm on output, then residual add
            x = x + self.post_attn_norm(self.attn(self.pre_attn_norm(x), is_causal, position_ids, attn_mask, n_prefix))
            x = x + self.post_ffn_norm(self.ffn(self.pre_ffn_norm(x)))
        return x


# ---------------------------------------------------------------------------
# Direction Embedding
# ---------------------------------------------------------------------------

class DirectionEmbedding(nn.Module):
    """Direction embeddings for the three passes.

    Forward is direction-neutral (no embedding added).
    Retro and correction get additive direction signals.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        # Only 2 directions need embeddings (retro + correction)
        # Forward is neutral — index 0 unused, kept for alignment with Direction enum
        self.embed = nn.Embedding(3, embed_dim)
        # Zero-init forward direction (never used, but keeps indexing clean)
        nn.init.zeros_(self.embed.weight.data[Direction.FORWARD])

    @property
    def weight(self) -> torch.Tensor:
        return self.embed.weight


# ---------------------------------------------------------------------------
# Correction Cross-Attention (with RoPE on Q/K)
# ---------------------------------------------------------------------------

class CorrectionCrossAttention(nn.Module):
    """Cross-attention from correction hidden states to forward/retro context.

    Single layer applied after all shared blocks, before ln_f.
    Correction-specific params — no gradient conflict with forward blocks.
    Zero-init output projection for residual safety (starts as identity).

    Uses GQA structure matching the main attention for consistency,
    and applies RoPE to both query and key positions.

    CAUSAL masking: query position i attends to fwd_hidden[0..i] and
    retro_hidden[0..i] only. Prevents future token leakage through
    residual stream of fwd/retro hidden states.

    Uses FlexAttention (PyTorch 2.5+) for Flash-like kernel performance
    with the [causal|causal] cross-attention mask pattern. Falls back
    to SDPA with float mask if FlexAttention is unavailable.
    """

    # Shared mask caches across all instances
    _flex_mask_cache: dict[tuple, object] = {}
    _sdpa_mask_cache: dict[tuple, torch.Tensor] = {}

    def __init__(self, config: ReentrantConfig, rope: RotaryPositionEmbedding):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_q_per_kv = config.n_q_per_kv
        self.head_dim = config.head_dim
        self.embed_dim = config.embed_dim
        self.rope = rope

        self.ln_q = RMSNorm(config.embed_dim)
        self.q_proj = nn.Linear(config.embed_dim, config.n_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(config.embed_dim, config.n_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.embed_dim, config.n_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * config.head_dim, config.embed_dim, bias=False)

        self.q_norm = RMSNorm(config.head_dim)
        self.k_norm = RMSNorm(config.head_dim)

        # Zero-init output for residual safety
        nn.init.zeros_(self.o_proj.weight)

        # Position-level gate: model chooses where cross-attention helps
        self.gate_ln = RMSNorm(config.embed_dim)
        self.position_gate = nn.Sequential(
            nn.Linear(config.embed_dim, config.embed_dim // 4),
            nn.GELU(),
            nn.Linear(config.embed_dim // 4, 1),
        )
        # Bias toward active (sigmoid(2.0) ≈ 0.88) — starts near-transparent
        nn.init.constant_(self.position_gate[-1].bias, 2.0)

    def forward(
        self,
        corr_hidden: torch.Tensor,
        fwd_context: torch.Tensor,
        retro_context: torch.Tensor,
        position_ids: torch.Tensor,
        query_context: Optional[torch.Tensor] = None,
        query_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Cross-attend from correction to forward/retro hidden states.

        Args:
            corr_hidden: [B, T, C] — correction hidden (token positions only)
            fwd_context: [B, T, C] — forward hidden (detached)
            retro_context: [B, T, C] — retro hidden (detached)
            position_ids: [T] — token position IDs for RoPE
            query_context: [B, K, C] — agentic query vectors (optional)
            query_positions: [B, K] int64 — error positions for RoPE (optional)

        Returns:
            corr_hidden + cross_attn_out: [B, T, C]
        """
        B, T, C = corr_hidden.shape
        device = corr_hidden.device

        # Project Q from correction, K/V from fwd and retro separately
        # (avoids large [B,2T,C] cat — post-projection cat is 3x smaller with GQA)
        q = self.q_proj(self.ln_q(corr_hidden)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k_fwd = self.k_proj(fwd_context).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        k_retro = self.k_proj(retro_context).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_fwd = self.v_proj(fwd_context).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_retro = self.v_proj(retro_context).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # QK-Norm
        q = self.q_norm(q)
        k_fwd = self.k_norm(k_fwd)
        k_retro = self.k_norm(k_retro)

        # RoPE — all represent same positions 0..T-1, applied once per tensor
        cos, sin = self.rope.get_cos_sin(position_ids)
        q = _apply_rotary(q, cos, sin)
        k_fwd = _apply_rotary(k_fwd, cos, sin)
        k_retro = _apply_rotary(k_retro, cos, sin)

        # Cat K/V after projection+RoPE (kv_dim << embed_dim with GQA)
        k = torch.cat([k_fwd, k_retro], dim=2)  # [B, KV_H, 2T, D]
        v = torch.cat([v_fwd, v_retro], dim=2)

        # Append agentic query KV if provided
        if query_context is not None:
            K_q = query_context.shape[1]
            k_q = self.k_proj(query_context).view(B, K_q, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v_q = self.v_proj(query_context).view(B, K_q, self.n_kv_heads, self.head_dim).transpose(1, 2)
            k_q = self.k_norm(k_q)
            # RoPE at per-batch error positions: query_positions is [B, K]
            # Index cos/sin cached tables directly for correct per-batch positional encoding
            q_cos = self.rope.cos_cached[query_positions].unsqueeze(1)  # [B, 1, K, D]
            q_sin = self.rope.sin_cached[query_positions].unsqueeze(1)  # [B, 1, K, D]
            k_q = _apply_rotary(k_q, q_cos, q_sin)
            if k_q.dtype != v_q.dtype:
                k_q = k_q.to(v_q.dtype)
            k = torch.cat([k, k_q], dim=2)  # [B, KV_H, 2T+K, D]
            v = torch.cat([v, v_q], dim=2)

        # QK-norm promotes Q/K to fp32; V stays bf16 under autocast.
        # flex_attention requires uniform dtype.
        if q.dtype != v.dtype:
            q = q.to(v.dtype)
            k = k.to(v.dtype)

        if query_context is not None:
            # SDPA with explicit mask: [causal|causal|global] — queries visible from all Q positions
            causal = torch.tril(torch.ones(T, T, device=device, dtype=q.dtype))
            mask = torch.cat([causal, causal, torch.ones(T, K_q, device=device, dtype=q.dtype)], dim=1)
            mask = mask.log().unsqueeze(0).unsqueeze(0)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        elif HAS_FLEX_ATTENTION:
            block_mask = self._get_flex_mask(T, device)
            attn_out = flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True)
        else:
            # Fallback: SDPA with float mask (forces math backend — slower)
            mask = self._get_sdpa_mask(T, device)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        gate = torch.sigmoid(self.position_gate(self.gate_ln(corr_hidden)))  # [B, T, 1]
        return corr_hidden + gate * self.o_proj(attn_out)

    @classmethod
    def _get_flex_mask(cls, T: int, device: torch.device):
        """Cached FlexAttention block mask for [causal|causal] cross-attention."""
        key = (T, str(device))
        if key not in cls._flex_mask_cache:
            def mask_mod(b, h, q_idx, kv_idx):
                fwd_ok = (kv_idx < T) & (kv_idx <= q_idx)
                retro_ok = (kv_idx >= T) & ((kv_idx - T) <= q_idx)
                return fwd_ok | retro_ok
            cls._flex_mask_cache[key] = create_block_mask(
                mask_mod, B=None, H=None, Q_LEN=T, KV_LEN=2 * T, device=device,
            )
        return cls._flex_mask_cache[key]

    @classmethod
    def _get_sdpa_mask(cls, T: int, device: torch.device) -> torch.Tensor:
        """Fallback: float mask [1, 1, T, 2T] for SDPA."""
        key = (T, device)
        if key not in cls._sdpa_mask_cache:
            causal_block = torch.tril(torch.ones(T, T, device=device))
            mask = torch.cat([causal_block, causal_block], dim=1)
            cls._sdpa_mask_cache[key] = mask.log().unsqueeze(0).unsqueeze(0)
        return cls._sdpa_mask_cache[key]


# ---------------------------------------------------------------------------
# Error Predictor
# ---------------------------------------------------------------------------

class ErrorPredictor(nn.Module):
    """Predicts which positions have incorrect predictions.

    Trained per correction/refinement round on remaining errors.
    Output feeds into position selection for next round.

    Bias initialized to +1.0 so default is to predict error (correction active).
    """

    def __init__(self, config: ReentrantConfig):
        super().__init__()
        C = config.embed_dim
        H = C // 2
        self.net = nn.Sequential(
            RMSNorm(C),
            nn.Linear(C, H, bias=False),
            nn.GELU(),
            nn.Linear(H, H, bias=False),
            nn.GELU(),
            nn.Linear(H, 1),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Predict error logits per position.

        Args:
            hidden: [B, T, C] — DETACHED from forward/correction/refinement graph

        Returns:
            error_logits: [B, T, 1] — raw logits (apply sigmoid for probabilities)
        """
        return self.net(hidden)


# ---------------------------------------------------------------------------
# Iteration Halt Predictor (standalone — not owned by model)
# ---------------------------------------------------------------------------

class IterationHaltPredictor(nn.Module):
    """Predicts when additional correction iterations stop helping.

    Standalone module with its own optimizer. Trains on experience buffer
    of (features, did_help) pairs collected during no_grad iteration.

    6 scalar features:
        iteration_num (normalized), current_bpt, delta_from_fwd,
        delta_from_prev, fwd_bpt, corr0_bpt
    """

    def __init__(self, device: str = "cuda", lr: float = 1e-3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        # Bias toward "continue" (negative logit = low halt probability)
        nn.init.constant_(self.net[-1].bias, -1.0)

        self.experience_buffer = collections.deque(maxlen=2000)
        self.min_experience = 50
        self.optimizer = None  # Created lazily after .to(device)
        self._lr = lr
        self.total_halts = 0
        self._last_train_loss = 0.0

    def _ensure_optimizer(self):
        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(self.parameters(), lr=self._lr)

    def compute_features(
        self,
        iteration: int,
        max_iterations: int,
        current_bpt: float,
        fwd_bpt: float,
        prev_bpt: float,
        corr0_bpt: float,
    ) -> torch.Tensor:
        """Build 6-feature vector for halt prediction."""
        device = self.net[0].weight.device
        return torch.tensor([
            iteration / max(max_iterations, 1),  # normalized iteration
            current_bpt,
            fwd_bpt - current_bpt,               # delta from fwd
            prev_bpt - current_bpt,               # delta from prev
            fwd_bpt,
            corr0_bpt,
        ], device=device, dtype=torch.float32)

    def predict_halt(self, features: torch.Tensor) -> float:
        """Return halt probability (0-1)."""
        with torch.no_grad():
            logit = self.net(features.unsqueeze(0))
            return torch.sigmoid(logit).item()

    def record_experience(self, features: torch.Tensor, did_help: bool):
        """Store (features, label) for training. Label=1 means should halt (didn't help)."""
        self.experience_buffer.append((features.detach().cpu(), 0.0 if did_help else 1.0))

    def train_step(self):
        """Train on random mini-batch from experience buffer."""
        if len(self.experience_buffer) < self.min_experience:
            return
        self._ensure_optimizer()

        batch = random.sample(list(self.experience_buffer), min(64, len(self.experience_buffer)))
        device = self.net[0].weight.device
        feats = torch.stack([b[0] for b in batch]).to(device)
        labels = torch.tensor([b[1] for b in batch], device=device).unsqueeze(-1)

        logits = self.net(feats)
        loss = F.binary_cross_entropy_with_logits(logits, labels)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self._last_train_loss = loss.item()

    def get_stats(self) -> dict:
        return {
            'experience_count': len(self.experience_buffer),
            'train_loss': self._last_train_loss,
            'total_halts': self.total_halts,
        }


# ---------------------------------------------------------------------------
# Dynamic State Queries (Level 1: input-dependent state pooling)
# ---------------------------------------------------------------------------

class SelfInterrogator(nn.Module):
    """Two-stage self-interrogation for state vector extraction.

    The model examines its own predictions to decide what to re-examine:

    Stage 1 — "Which of my predictions should I worry about?"
      42 learned selectors attend into prediction embeddings.
      Selectors learn to find predictions worth interrogating
      (uncertain, surprising, contradictory).

    Stage 2 — "What in my thinking produced those?"
      Stage 1 output attends into hidden states. The model examines
      its own representations through the lens of selected predictions.

    Both o_projs zero-init → at init, output = selectors (= current seeds).
    As training proceeds, predictions drive everything.

    No causal mask needed: state vectors are read-only prefix in correction,
    intentionally summarizing the full sequence. Leak protection is in
    correction's own mask (State→Token blocked, Token→Token causal).
    """

    def __init__(self, n_queries: int, embed_dim: int, n_heads: int = 4):
        super().__init__()
        self.n_queries = n_queries
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads

        # Learned selectors — "what types of predictions to look for"
        self.selectors = nn.Parameter(torch.zeros(n_queries, embed_dim))

        # Stage 1: selectors attend into prediction embeddings
        self.s1_ln_q = RMSNorm(embed_dim)
        self.s1_ln_kv = RMSNorm(embed_dim)
        self.s1_q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.s1_k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.s1_v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.s1_o_proj = nn.Linear(embed_dim, embed_dim, bias=False)  # zero-init

        # Stage 2: selected predictions attend into hidden states
        self.s2_ln_q = RMSNorm(embed_dim)
        self.s2_ln_kv = RMSNorm(embed_dim)
        self.s2_q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.s2_k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.s2_v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.s2_o_proj = nn.Linear(embed_dim, embed_dim, bias=False)  # zero-init

    def _cross_attn(self, q, kv_input, v_input, ln_q, ln_kv, q_proj, k_proj, v_proj, o_proj):
        """Multi-head cross-attention. q can be [Q, C] (unbatched) or [B, Q, C]."""
        B = kv_input.shape[0]
        Skv = kv_input.shape[1]
        H, D = self.n_heads, self.head_dim

        if q.dim() == 2:
            Sq = q.shape[0]
            q = q_proj(ln_q(q)).unsqueeze(0).expand(B, -1, -1)
        else:
            Sq = q.shape[1]
            q = q_proj(ln_q(q))

        k = k_proj(ln_kv(kv_input))
        v = v_proj(v_input)

        q = q.view(B, Sq, H, D).transpose(1, 2)
        k = k.view(B, Skv, H, D).transpose(1, 2)
        v = v.view(B, Skv, H, D).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * (D ** -0.5)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, Sq, self.embed_dim)
        return o_proj(out)

    def forward(self, hidden: torch.Tensor, pred_embeds: torch.Tensor) -> torch.Tensor:
        """
        hidden:      [B, T, C] — model's internal representations (detached)
        pred_embeds: [B, T, C] — token_embed(predicted_tokens) (detached)

        Returns:     [B, n_queries, C] — state vectors for correction
        """
        # Stage 1: selectors attend into predictions
        # "Which of my predictions should I examine?"
        selected = self.selectors.unsqueeze(0) + self._cross_attn(
            self.selectors, pred_embeds, pred_embeds,
            self.s1_ln_q, self.s1_ln_kv,
            self.s1_q_proj, self.s1_k_proj, self.s1_v_proj, self.s1_o_proj,
        )  # [B, 42, C]

        # Stage 2: selected predictions attend into hidden states
        # "What in my thinking led to those predictions?"
        state_vecs = selected + self._cross_attn(
            selected, hidden, hidden,
            self.s2_ln_q, self.s2_ln_kv,
            self.s2_q_proj, self.s2_k_proj, self.s2_v_proj, self.s2_o_proj,
        )  # [B, 42, C]

        return state_vecs


# ---------------------------------------------------------------------------
# Agentic Query Head (Level 3: targeted refinement at error positions)
# ---------------------------------------------------------------------------

class AgenticQueryHead(nn.Module):
    """Targeted cross-attention from error positions into prior hidden states.

    4-head cross-attention with causal masking. The model's "self-API":
    at error positions, query fwd/retro context for specific information.

    Returns [B, K, C] query context — curated information about errors from
    the previous round. This becomes cross-attention context for the block
    stack, NOT an additive injection to token embeddings.
    """

    def __init__(self, config: ReentrantConfig, n_heads: int = 4):
        super().__init__()
        C = config.embed_dim
        self.n_heads = n_heads
        self.head_dim = C // n_heads
        self.scale = self.head_dim ** -0.5

        self.ln_q = RMSNorm(C)
        self.q_proj = nn.Linear(C, C, bias=False)
        self.ln_kv = RMSNorm(C)
        self.k_proj = nn.Linear(C, C, bias=False)
        self.v_proj = nn.Linear(C, C, bias=False)
        self.o_proj = nn.Linear(C, C, bias=False)  # zero-init

    def forward(self, corr_hidden, error_indices, query_valid,
                fwd_hidden, retro_hidden, state_vecs=None):
        """
        corr_hidden:   [B, T, C] detached
        error_indices: [B, K] int64 (padded)
        query_valid:   [B, K] bool
        fwd_hidden:    [B, T, C] detached
        retro_hidden:  [B, T, C] detached
        state_vecs:    [B, S, C] optional — re-extracted state summary (globally visible)
        Returns: query_context [B, K, C] — curated error context for cross-attn
        """
        B, T, C = corr_hidden.shape
        K = error_indices.shape[1]
        H, D = self.n_heads, self.head_dim

        idx_expand = error_indices.unsqueeze(-1).expand(B, K, C)
        q_input = torch.gather(corr_hidden, 1, idx_expand)  # [B, K, C]

        q = self.q_proj(self.ln_q(q_input)).view(B, K, H, D).transpose(1, 2)

        # Context: fwd + retro + optional state summary
        context = torch.cat([fwd_hidden, retro_hidden], dim=1)  # [B, 2T, C]
        if state_vecs is not None:
            context = torch.cat([context, state_vecs], dim=1)  # [B, 2T+S, C]
        L = context.shape[1]

        kv_normed = self.ln_kv(context)
        k = self.k_proj(kv_normed).view(B, L, H, D).transpose(1, 2)
        v = self.v_proj(context).view(B, L, H, D).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Causal mask for fwd/retro positions, global visibility for state_vecs
        positions = torch.arange(T, device=q.device)
        context_pos = positions.unsqueeze(0).expand(B, -1)
        context_pos = torch.cat([context_pos, context_pos], dim=1)  # [B, 2T]
        query_pos = torch.gather(positions.unsqueeze(0).expand(B, -1), 1, error_indices)  # [B, K]
        causal_mask = context_pos.unsqueeze(1) <= query_pos.unsqueeze(2)  # [B, K, 2T]
        if state_vecs is not None:
            # State vecs globally visible from all query positions
            S = state_vecs.shape[1]
            state_visible = torch.ones(B, K, S, device=q.device, dtype=torch.bool)
            causal_mask = torch.cat([causal_mask, state_visible], dim=2)  # [B, K, 2T+S]
        padding_mask = query_valid.unsqueeze(2).expand_as(causal_mask)
        full_mask = (causal_mask & padding_mask).unsqueeze(1)  # [B, 1, K, L]

        attn = attn.masked_fill(~full_mask, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        # Fix: softmax([-inf,...]) = NaN for invalid queries; zero them out
        attn = attn.nan_to_num(0.0)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, K, C)
        out = self.o_proj(out) * query_valid.unsqueeze(-1).float()

        return out  # [B, K, C] — sparse context for cross-attn delivery


# ---------------------------------------------------------------------------
# Retro Delta Update (Level 4: lightweight retro correction at changed positions)
# ---------------------------------------------------------------------------

class RetroDeltaUpdate(nn.Module):
    """Lightweight update to retro_hidden where predictions changed.

    When predictions change from old_preds to new_preds at certain positions,
    projects the embedding delta through a learned transformation to update
    retro's backward analysis at those positions.

    Zero-init → starts as no-op.
    """

    def __init__(self, config: ReentrantConfig):
        super().__init__()
        C = config.embed_dim
        self.ln = RMSNorm(C)
        self.proj = nn.Linear(C, C, bias=False)  # zero-init

    def forward(self, retro_hidden, old_pred_embed, new_pred_embed, changed_mask):
        """
        retro_hidden:    [B, T, C] — current retro hidden states
        old_pred_embed:  [B, T, C] — token embeddings of old predictions
        new_pred_embed:  [B, T, C] — token embeddings of new predictions
        changed_mask:    [B, T] bool — True where predictions changed

        Returns: updated retro_hidden [B, T, C]
        """
        pred_delta = new_pred_embed - old_pred_embed  # [B, T, C]
        update = self.proj(self.ln(pred_delta))       # [B, T, C]
        # Apply only at changed positions
        mask = changed_mask.unsqueeze(-1).float()     # [B, T, 1]
        return retro_hidden + update * mask


# ---------------------------------------------------------------------------
# Attention Mask Construction
# ---------------------------------------------------------------------------

def build_attention_masks(
    config: ReentrantConfig,
    T: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> dict[str, list[Optional[torch.Tensor]]]:
    """Precompute per-layer attention masks for all three passes.

    Returns dict with keys 'forward', 'retro', 'correction', each a list
    of per-layer masks (None means use is_causal=True in SDPA).

    For forward: sliding window layers get causal+window mask, full layers get None (SDPA causal).
    For retro: all layers get explicit anti-causal mask (with window for SW layers).
    For correction: computed separately since it has state prefix.
    """
    masks = {"forward": [], "retro": [], "correction": []}
    w = config.sliding_window

    # Precompute the two unique mask patterns per pass (shared across layers)
    # --- Forward ---
    # Full causal: None (SDPA handles is_causal=True)
    # SW causal: lower-triangular banded
    fwd_sw_mask = torch.tril(torch.ones(T, T, device=device, dtype=dtype),
                             diagonal=0) - torch.tril(torch.ones(T, T, device=device, dtype=dtype),
                                                      diagonal=-w)
    fwd_sw_mask = fwd_sw_mask.log().unsqueeze(0).unsqueeze(0)

    # --- Retro ---
    # Full anti-causal: upper-triangular
    retro_full_mask = torch.triu(torch.ones(T, T, device=device, dtype=dtype)).log().unsqueeze(0).unsqueeze(0)
    # SW anti-causal: upper-triangular banded
    retro_sw_mask = torch.triu(torch.ones(T, T, device=device, dtype=dtype),
                               diagonal=0) - torch.triu(torch.ones(T, T, device=device, dtype=dtype),
                                                        diagonal=w)
    retro_sw_mask = retro_sw_mask.log().unsqueeze(0).unsqueeze(0)

    for layer_idx in range(config.n_blocks):
        is_sw = config.is_sliding_window_layer(layer_idx)
        masks["forward"].append(fwd_sw_mask if is_sw else None)
        masks["retro"].append(retro_sw_mask if is_sw else retro_full_mask)

    return masks


def build_correction_masks(
    config: ReentrantConfig,
    T: int,
    n_prefix: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> list[Optional[torch.Tensor]]:
    """Precompute per-layer correction masks.

    Masking scheme prevents ground-truth token leakage:
      - State ↔ State: bidirectional (fwd/retro vecs interact freely)
      - State → Tokens: BLOCKED (prevents relay leak through state vecs)
      - Tokens → State: allowed (read-only cross-pass context)
      - Tokens → Tokens: CAUSAL (no future ground-truth access)
    Bidirectional context comes from state vecs and cross-attention to
    fwd_hidden/retro_hidden.
    """
    total = n_prefix + T
    w = config.sliding_window

    # Build the two unique correction mask patterns, then share references
    def _build_corr_mask(causal_token_block: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros(total, total, device=device, dtype=dtype)
        mask[:n_prefix, :n_prefix] = 1.0  # state vecs see each other (fwd ↔ retro)
        mask[:, :n_prefix] = 1.0          # tokens can read state vecs
        mask[n_prefix:, n_prefix:] = causal_token_block
        return mask.log().unsqueeze(0).unsqueeze(0)

    # Full causal among tokens
    full_causal = torch.tril(torch.ones(T, T, device=device, dtype=dtype))
    corr_full_mask = _build_corr_mask(full_causal)

    # SW causal among tokens (banded lower-triangular)
    sw_causal = torch.tril(torch.ones(T, T, device=device, dtype=dtype),
                           diagonal=0) - torch.tril(torch.ones(T, T, device=device, dtype=dtype),
                                                    diagonal=-w)
    corr_sw_mask = _build_corr_mask(sw_causal)

    return [corr_sw_mask if config.is_sliding_window_layer(i) else corr_full_mask
            for i in range(config.n_blocks)]


# ---------------------------------------------------------------------------
# Reentrant Transformer
# ---------------------------------------------------------------------------

class ReentrantTransformer(nn.Module):
    """Reentrant Transformer — modernized three-pass architecture.

    Forward (causal) → Retro (anti-causal) → Correction (bidirectional + cross-attention).
    All passes share the same blocks, differentiated by direction embeddings and masks.
    """

    def __init__(self, config: ReentrantConfig):
        super().__init__()
        self.config = config

        # RoPE (shared across all layers and passes)
        self.rope = RotaryPositionEmbedding(config.head_dim, config.seq_length * 4, config.rope_theta)

        # Token embedding (no positional — RoPE handles position inside attention)
        self.token_embed = nn.Embedding(config.vocab_size, config.embed_dim)

        # Direction embeddings
        self.direction_embed = DirectionEmbedding(config.embed_dim)

        # Shared transformer blocks
        self.blocks = nn.ModuleList([
            ReentrantBlock(config, layer_idx, self.rope)
            for layer_idx in range(config.n_blocks)
        ])

        # Final norm + output head (untied weights)
        self.ln_f = RMSNorm(config.embed_dim)
        self.output = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

        # State token system: self-interrogation (predictions as lens into hidden states)
        self.fwd_interrogator = SelfInterrogator(config.n_state_vecs, config.embed_dim)
        self.retro_interrogator = SelfInterrogator(config.n_state_vecs, config.embed_dim)
        # Learned positional embeddings for state prefix positions
        self.state_pos_embed = nn.Embedding(config.n_state_vecs, config.embed_dim)
        self.retro_state_pos_embed = nn.Embedding(config.n_state_vecs, config.embed_dim)

        # Correction cross-attention (after shared blocks, before ln_f)
        self.corr_cross_attn = CorrectionCrossAttention(config, self.rope)

        # Interleaved cross-attention (single shared module called at each interval)
        self.cross_attn_interval = config.cross_attn_interval
        if config.cross_attn_interval > 0:
            self.cross_attn_block_indices = [
                i for i in range(config.n_blocks)
                if (i + 1) % config.cross_attn_interval == 0
            ]  # interval=4 → blocks 3,7,11,...,47
            self.shared_cross_attn = CorrectionCrossAttention(config, self.rope)
        else:
            self.cross_attn_block_indices = []
            self.shared_cross_attn = None

        # Agentic attention: targeted refinement at error positions
        self.agentic_query = AgenticQueryHead(config)
        self.retro_update = RetroDeltaUpdate(config)

        # Iteration index embedding — tells model which refinement round
        # Zero-init: starts as no-op, correction (idx 0) always stays zero
        max_rounds = max(config.max_query_rounds + 1, 2)  # at least 2 for correction + 1 round
        self.iteration_embed = nn.Embedding(max_rounds, config.embed_dim)

        # Error predictor
        self.error_predictor = ErrorPredictor(config)

        # Gradient checkpointing
        self.gradient_checkpointing = config.gradient_checkpointing
        self.selective_checkpointing = False  # set by training script (--sac)

        # Mask cache
        self._mask_cache: dict = {}

        self._init_weights()
        self._print_param_counts()

    def _init_weights(self) -> None:
        """Initialize weights following modern conventions.

        - Normal(0, 0.02) for most projections
        - GPT-2 scaled init for residual outputs: Normal(0, 0.02 / sqrt(2 * n_blocks))
        - RMSNorm weights to 1.0
        - Zero-init cross-attention output (residual safety)
        - Error predictor bias toward "wrong"
        """
        n_blocks = self.config.n_blocks
        residual_std = 0.02 / math.sqrt(2 * n_blocks)

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                # SwiGLU w_down and attention o_proj get scaled init
                if name.endswith(".w_down") or (name.endswith(".o_proj") and "corr_cross_attn" not in name and "shared_cross_attn" not in name):
                    nn.init.normal_(module.weight, mean=0.0, std=residual_std)
                elif module is not self.output:  # Don't re-init output head here
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

        # Output head init
        nn.init.normal_(self.output.weight, mean=0.0, std=0.02)

        # Self-interrogators: zero-init both o_projs (starts as just selectors)
        for interrogator in [self.fwd_interrogator, self.retro_interrogator]:
            nn.init.zeros_(interrogator.s1_o_proj.weight)
            nn.init.zeros_(interrogator.s2_o_proj.weight)

        # Agentic query head: zero-init output (starts as no-op)
        nn.init.zeros_(self.agentic_query.o_proj.weight)

        # Retro delta update: zero-init projection (starts as no-op)
        nn.init.zeros_(self.retro_update.proj.weight)

        # Iteration embedding — zero-init (all rounds start identical)
        nn.init.zeros_(self.iteration_embed.weight)

        # Re-apply special inits
        nn.init.zeros_(self.corr_cross_attn.o_proj.weight)
        nn.init.constant_(self.corr_cross_attn.position_gate[-1].bias, 2.0)
        if self.shared_cross_attn is not None:
            nn.init.zeros_(self.shared_cross_attn.o_proj.weight)
            nn.init.constant_(self.shared_cross_attn.position_gate[-1].bias, 2.0)
        nn.init.constant_(self.error_predictor.net[-1].bias, 1.0)

        # Direction forward slot stays zero
        nn.init.zeros_(self.direction_embed.embed.weight.data[Direction.FORWARD])

    def _print_param_counts(self) -> None:
        n_params = sum(p.numel() for p in self.parameters())
        n_block = sum(p.numel() for p in self.blocks[0].parameters()) if len(self.blocks) > 0 else 0
        n_cross_attn = sum(p.numel() for p in self.corr_cross_attn.parameters())
        n_error_gate = sum(p.numel() for p in self.error_predictor.parameters())
        n_fwd_q = sum(p.numel() for p in self.fwd_interrogator.parameters())
        n_retro_q = sum(p.numel() for p in self.retro_interrogator.parameters())
        n_state_pos = self.state_pos_embed.weight.numel() + self.retro_state_pos_embed.weight.numel()

        print(f"ReentrantTransformer: {n_params / 1e6:.1f}M parameters")
        print(f"  Blocks: {self.config.n_blocks} x {n_block / 1e6:.1f}M = {n_block * self.config.n_blocks / 1e6:.1f}M")
        print(f"  Token embed: {self.token_embed.weight.numel() / 1e6:.1f}M")
        print(f"  Output head: {self.output.weight.numel() / 1e6:.1f}M (untied)")
        print(f"  Corr cross-attn: {n_cross_attn / 1e6:.1f}M (final, with position gate)")
        if self.shared_cross_attn is not None:
            n_shared = sum(p.numel() for p in self.shared_cross_attn.parameters())
            print(f"  Shared cross-attn: {n_shared / 1e6:.1f}M (1 module x {len(self.cross_attn_block_indices)} calls)")
        n_agentic = sum(p.numel() for p in self.agentic_query.parameters())
        n_retro_upd = sum(p.numel() for p in self.retro_update.parameters())
        n_iter_embed = self.iteration_embed.weight.numel()
        print(f"  Error predictor: {n_error_gate / 1e6:.2f}M")
        print(f"  Self-interrogators: {(n_fwd_q + n_retro_q) / 1e6:.1f}M (fwd {n_fwd_q/1e6:.1f}M + retro {n_retro_q/1e6:.1f}M)")
        print(f"  Agentic query head: {n_agentic / 1e6:.1f}M")
        print(f"  Retro delta update: {n_retro_upd / 1e6:.1f}M")
        print(f"  Iteration embed: {n_iter_embed / 1e6:.4f}M")
        print(f"  State pos embed: {n_state_pos / 1e6:.4f}M ({self.config.n_state_vecs} vecs x 2 passes)")
        sw_count = sum(1 for i in range(self.config.n_blocks) if self.config.is_sliding_window_layer(i))
        full_count = self.config.n_blocks - sw_count
        print(f"  Attention: {sw_count} SW + {full_count} Full (3:1 pattern, window={self.config.sliding_window})")
        print(f"  Block mode: {'parallel' if self.config.parallel_blocks else 'sequential'}")

    # -------------------------------------------------------------------
    # Mask helpers
    # -------------------------------------------------------------------

    def _get_masks(self, T: int, device: torch.device, dtype: torch.dtype) -> dict:
        """Get or build cached attention masks for sequence length T."""
        key = (T, device, dtype)
        if key not in self._mask_cache:
            masks = build_attention_masks(self.config, T, device, dtype)
            n_prefix = 2 * self.config.n_state_vecs
            corr_masks = build_correction_masks(self.config, T, n_prefix, device, dtype)
            masks["correction"] = corr_masks
            self._mask_cache[key] = masks
        return self._mask_cache[key]

    def _get_position_ids(self, T: int, device: torch.device) -> torch.Tensor:
        """Position IDs 0..T-1 for RoPE."""
        return torch.arange(T, device=device)

    def _get_state_pos_ids(self, n: int, device: torch.device) -> torch.Tensor:
        """Position IDs for state embeddings."""
        return torch.arange(n, device=device)

    # -------------------------------------------------------------------
    # State attention pooling
    # -------------------------------------------------------------------

    # -------------------------------------------------------------------
    # Block runners (for gradient checkpointing — must be static-like)
    # -------------------------------------------------------------------

    @staticmethod
    def _run_block(
        block: ReentrantBlock,
        x: torch.Tensor,
        direction: Direction,
        position_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        n_prefix: int,
    ) -> torch.Tensor:
        # Precompute is_causal outside the compiled boundary so dynamo
        # guards on a bool (2 values) instead of Direction enum identity
        is_causal = (direction == Direction.FORWARD and attn_mask is None
                     and not block.attn.is_sliding)
        return block(x, is_causal, position_ids, attn_mask, n_prefix)

    # -------------------------------------------------------------------
    # Three passes
    # -------------------------------------------------------------------

    def forward_pass(self, tokens: torch.Tensor, return_logits: bool = False) -> ForwardOutput:
        """Forward pass: causal self-attention, direction-neutral.

        Args:
            tokens: [B, T] input token IDs
            return_logits: if True, compute full [B,T,V] logits (warmup only).
                Training uses chunked CE on hidden directly — skip to save ~820MB.

        Returns:
            ForwardOutput(logits, hidden, state_vecs)
        """
        B, T = tokens.shape
        device = tokens.device
        # Use autocast dtype for mask building if in amp, else float32
        dtype = torch.float32

        pos_ids = self._get_position_ids(T, device)
        masks = self._get_masks(T, device, dtype)

        # No direction embedding — forward is neutral
        x = self.token_embed(tokens)

        capture_indices = set(self.cross_attn_block_indices)
        intermediates = [] if capture_indices else None

        for i, block in enumerate(self.blocks):
            mask = masks["forward"][i]
            if self.gradient_checkpointing and self.training:
                ckpt_kw = dict(use_reentrant=False)
                if self.selective_checkpointing and HAS_SAC:
                    ckpt_kw['context_fn'] = _sac_context_fn
                x = checkpoint(
                    self._run_block,
                    block, x, Direction.FORWARD, pos_ids, mask, 0,
                    **ckpt_kw,
                )
            else:
                x = block(x, Direction.FORWARD, pos_ids, mask, n_prefix=0)

            if intermediates is not None and i in capture_indices:
                intermediates.append(x.detach())

        hidden = x
        logits = self.output(self.ln_f(x)) if return_logits else None

        # State vectors computed in training loop via self-interrogation (needs predictions)
        return ForwardOutput(logits=logits, hidden=hidden, state_vecs=None, intermediates=intermediates)

    def retro_pass(self, tokens: torch.Tensor, return_logits: bool = False) -> RetroOutput:
        """Retrodiction pass: anti-causal attention.

        Uses explicit anti-causal mask (not flip trick — RoPE breaks flipping).
        Same position IDs as forward — anti-causal mask handles directionality.

        Args:
            tokens: [B, T] input token IDs (forward predictions)
            return_logits: if True, compute full [B,T,V] logits (warmup only).
                Training uses chunked CE on hidden_graph directly — skip to save ~820MB.

        Returns:
            RetroOutput(logits, state_vecs, hidden)
        """
        B, T = tokens.shape
        device = tokens.device
        dtype = torch.float32

        pos_ids = self._get_position_ids(T, device)
        masks = self._get_masks(T, device, dtype)

        # Detach embeddings, add retro direction
        x = self.token_embed(tokens).detach() + self.direction_embed.weight[Direction.RETRODICTION]

        capture_indices = set(self.cross_attn_block_indices)
        intermediates = [] if capture_indices else None

        for i, block in enumerate(self.blocks):
            mask = masks["retro"][i]
            if self.gradient_checkpointing and self.training:
                ckpt_kw = dict(use_reentrant=False)
                if self.selective_checkpointing and HAS_SAC:
                    ckpt_kw['context_fn'] = _sac_context_fn
                x = checkpoint(
                    self._run_block,
                    block, x, Direction.RETRODICTION, pos_ids, mask, 0,
                    **ckpt_kw,
                )
            else:
                x = block(x, Direction.RETRODICTION, pos_ids, mask, n_prefix=0)

            if intermediates is not None and i in capture_indices:
                intermediates.append(x.detach())

        # Save pre-LN hidden for cross-attention (detached from retro graph)
        retro_hidden = x.detach()
        logits = self.output(self.ln_f(x)) if return_logits else None

        # State vectors computed in training loop via self-interrogation (needs predictions)
        return RetroOutput(logits=logits, state_vecs=None, hidden=retro_hidden,
                           intermediates=intermediates, hidden_graph=x)

    def correction_pass(
        self,
        tokens: torch.Tensor,
        fwd_state_vecs: torch.Tensor,
        retro_state_vecs: torch.Tensor,
        fwd_hidden: torch.Tensor,
        retro_hidden: torch.Tensor,
        fwd_intermediates: Optional[list[torch.Tensor]] = None,
        retro_intermediates: Optional[list[torch.Tensor]] = None,
        iteration_idx: int = 0,
        query_context: Optional[torch.Tensor] = None,
        query_positions: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[list[torch.Tensor]]]:
        """Correction pass: shared blocks + cross-attention.

        Prepends [fwd_state; retro_state] as prefix to token sequence.

        Interleaved depth-matched cross-attn to fwd/retro intermediates at
        block depths + final cross-attn. For refinement rounds, the caller
        passes predictions as tokens and the same fwd/retro intermediates.

        Args:
            tokens: [B, T] input token IDs (original tokens or prev predictions)
            fwd_state_vecs: [B, n_state_vecs, C] from forward
            retro_state_vecs: [B, n_state_vecs, C] from retro
            fwd_hidden: [B, T, C] forward/prev-round hidden (detached)
            retro_hidden: [B, T, C] retro hidden (detached)
            fwd_intermediates: list of [B, T, C] depth-matched fwd context
            retro_intermediates: list of [B, T, C] depth-matched retro context
            iteration_idx: which iteration (0=correction, 1=iter1, etc.)
            query_context: [B, K, C] agentic queries for final cross-attn
            query_positions: [B, K] int64 error positions for RoPE

        Returns:
            corr_hidden: [B, T, C] post-cross-attn hidden ON GRAPH
            corr_intermediates: list of [B, T, C] detached intermediates at cross-attn depths,
                                or None if no cross-attn block indices
        """
        B, T = tokens.shape
        device = tokens.device
        dtype = torch.float32
        n_state = self.config.n_state_vecs
        n_prefix = 2 * n_state  # 84

        pos_ids = self._get_position_ids(T, device)
        masks = self._get_masks(T, device, dtype)

        # Token embeddings (detached — embedding table trains only from forward)
        x_tokens = self.token_embed(tokens).detach()
        x_tokens = x_tokens + self.direction_embed.weight[Direction.CORRECTION]
        x_tokens = x_tokens + self.iteration_embed.weight[iteration_idx]

        # Forward state vectors with learned positional encoding
        state_pos = self._get_state_pos_ids(n_state, device)
        x_fwd_state = fwd_state_vecs + self.state_pos_embed(state_pos)

        # Retro state vectors with separate positional encoding
        x_retro_state = retro_state_vecs + self.retro_state_pos_embed(state_pos)

        # Concatenate: [fwd_state; retro_state; tokens] = [B, n_prefix + T, C]
        x = torch.cat([x_fwd_state, x_retro_state, x_tokens], dim=1)

        # Depth-matched interleaved cross-attn to fwd/retro intermediates
        block_to_cross_attn = {}
        if fwd_intermediates is not None and retro_intermediates is not None:
            for idx, block_idx in enumerate(self.cross_attn_block_indices):
                block_to_cross_attn[block_idx] = idx

        # Capture intermediates after cross-attn at each depth
        capture_indices = set(self.cross_attn_block_indices)
        corr_intermediates = [] if capture_indices else None

        for i, block in enumerate(self.blocks):
            mask = masks["correction"][i]
            if self.gradient_checkpointing and self.training:
                ckpt_kw = dict(use_reentrant=False)
                if self.selective_checkpointing and HAS_SAC:
                    ckpt_kw['context_fn'] = _sac_context_fn
                x = checkpoint(
                    self._run_block,
                    block, x, Direction.CORRECTION, pos_ids, mask, n_prefix,
                    **ckpt_kw,
                )
            else:
                x = block(x, Direction.CORRECTION, pos_ids, mask, n_prefix=n_prefix)

            # Interleaved cross-attn to depth-matched fwd/retro intermediates
            if i in block_to_cross_attn:
                ca_idx = block_to_cross_attn[i]
                corr_tokens = x[:, n_prefix:, :]
                corr_tokens = self.shared_cross_attn(
                    corr_tokens, fwd_intermediates[ca_idx], retro_intermediates[ca_idx], pos_ids)
                x = torch.cat([x[:, :n_prefix, :], corr_tokens], dim=1)

            # Capture AFTER cross-attn (rich, context-integrated representation)
            if corr_intermediates is not None and i in capture_indices:
                corr_intermediates.append(x[:, n_prefix:, :].detach())

        # Extract token positions only (after state prefix)
        corr_hidden = x[:, n_prefix:, :]  # [B, T, C]

        # Final cross-attention to forward/retro hidden states (+ optional queries)
        corr_hidden = self.corr_cross_attn(
            corr_hidden, fwd_hidden, retro_hidden, pos_ids,
            query_context=query_context, query_positions=query_positions)

        return corr_hidden, corr_intermediates

    # -------------------------------------------------------------------

    @staticmethod
    @torch.no_grad()
    def select_error_positions(error_mask, max_queries=128):
        """Vectorized top-K error position selection.

        Args:
            error_mask: [B, T] bool — True where prediction != target
            max_queries: cap on positions selected

        Returns:
            indices: [B, K] int64 (padded with 0)
            valid: [B, K] bool — True for real error positions
        """
        B, T = error_mask.shape
        K = min(max_queries, T)
        # Prioritize error positions, break ties randomly
        scores = error_mask.float() + torch.rand(B, T, device=error_mask.device) * 0.5
        _, indices = scores.topk(K, dim=1)
        valid = torch.gather(error_mask, 1, indices)
        return indices, valid

    def agentic_refine(self, prev_hidden, error_indices, query_valid,
                       fwd_hidden, retro_hidden, position_ids,
                       old_preds=None, new_preds=None, token_embed_fn=None,
                       state_vecs=None):
        """One round of agentic refinement with retro update.

        If old_preds/new_preds provided, updates retro_hidden at changed positions
        before generating queries.

        Args:
            prev_hidden: [B, T, C] detached correction hidden
            error_indices: [B, K] int64
            query_valid: [B, K] bool
            fwd_hidden: [B, T, C] detached
            retro_hidden: [B, T, C] detached
            position_ids: [T] for RoPE
            old_preds: [B, T] previous round predictions (None on round 0)
            new_preds: [B, T] current predictions (None on round 0)
            token_embed_fn: callable for embedding lookup
            state_vecs: [B, S, C] re-extracted state summary (globally visible context)

        Returns:
            refined: [B, T, C] on graph
        """
        # Update retro at changed positions
        if old_preds is not None and new_preds is not None:
            changed_mask = (old_preds != new_preds)
            with torch.no_grad():
                old_embed = token_embed_fn(old_preds).detach()
                new_embed = token_embed_fn(new_preds).detach()
            retro_hidden = self.retro_update(retro_hidden, old_embed, new_embed, changed_mask)

        # Generate targeted queries at error positions (with state context)
        query_injection = self.agentic_query(
            prev_hidden, error_indices, query_valid, fwd_hidden, retro_hidden,
            state_vecs=state_vecs)

        # Enrich and re-run cross-attention
        enriched = prev_hidden + query_injection
        return self.corr_cross_attn(enriched, fwd_hidden, retro_hidden, position_ids)
