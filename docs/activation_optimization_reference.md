# Activation Memory Optimization Reference

Reference for activation memory techniques applicable to the Reentrant Transformer.
Created March 2026 after evaluating the research landscape.

## Currently Implemented

### 1. Gradient Checkpointing (Per-Block)
- All 48 blocks use `torch.utils.checkpoint.checkpoint(use_reentrant=False)`
- Saves only block inputs (~12.6MB each), recomputes forward during backward
- Applied across all 3 passes (forward, retro, correction)
- Saves ~2-3GB per pass, costs ~200ms recomputation per pass

### 2. Selective Activation Checkpointing (SAC) — `--sac`
- Saves `aten.mm`, `aten.addmm`, `aten.bmm` outputs via `context_fn` policy
- Recomputes cheap ops (norms, RoPE, SiLU, pointwise)
- Eliminates ~90% of recomputation cost (~150ms saved per pass)
- Memory cost: ~5.4GB per pass (mm outputs for 48 blocks) vs ~600MB for full checkpointing
- Affordable with ~11.5GB headroom (only 1 pass graph alive at a time due to 3-phase backward)
- Note: Reduced benefit when combined with `--compile` (compiled blocks are opaque to SAC policy)

### 3. Chunked Cross-Entropy
- Never materializes [B*T, V] logits (~1.2GB for B=4, T=1024, V=100K)
- Processes in 256-token chunks: linear → CE → del logits
- Also used for predictions (argmax), soft targets, and target probs

### 4. 3-Phase Backward (Sequential Graph Freeing)
- fwd_loss.backward() → del fwd_out → retro_loss.backward() → del retro_out → corr_loss.backward()
- Only one pass's activation graph alive at a time
- ~600MB freed between phases for reuse

### 5. BF16 Mixed Precision (AMP)
- All forward/backward in BF16 via autocast
- 50% activation memory vs FP32
- GradScaler for numerical stability

### 6. Progressive Freeing (Iterative Chain)
- Each refinement round frees previous round's data after consuming
- ~530MB peak per round, stable across all rounds

### 7. Other Techniques
- Extract-then-free (argmax before del, saves ~820MB)
- Aggressive detach + del patterns throughout training loop
- Soft target precompute + reuse across all 3 phases
- MTP trained on detached hiddens (after forward graph freed)
- gc.disable() during training, collect only at saves
- Expandable segments (`PYTORCH_ALLOC_CONF=expandable_segments:True`)

## Not Yet Implemented — Future Options

### A. Per-Block Selective Checkpointing
**Effort: Low | Memory: +600MB per pass | Speed: ~25% faster backward**

Skip checkpointing for every Nth block. Uncheckpointed blocks keep all activations but never recompute.

```python
# Checkpoint only even-indexed blocks
if self.gradient_checkpointing and self.training and (i % 2 == 0):
    x = checkpoint(self._run_block, block, x, ..., use_reentrant=False)
else:
    x = self._run_block(block, x, ...)
```

24 uncheckpointed blocks × ~25MB = ~600MB extra per pass. With 11.5GB headroom, easily affordable. Eliminates 50% of recomputation. Can be combined with SAC for maximum speed.

### B. FP8 Activation Compression (COAT-style)
**Effort: High | Memory: 1.65x reduction | Speed: Neutral or faster**

Store checkpointed activations in FP8 (1 byte) instead of BF16 (2 bytes). Dequantize on backward instead of full recomputation.

Reference: [COAT: Compressing Optimizer states and Activation for Memory-Efficient FP8 Training](https://arxiv.org/abs/2410.19313)

Key insights from COAT:
- Per-tensor quantization for linear layers (TensorCore efficient)
- Per-group quantization (group_size=16) for non-linear layers
- RMSNorm: compressed 4x (4U → 1U)
- Activation functions (SiLU, multiply): compressed 2x (8U → 4U)
- RoPE, FlashAttention: kept uncompressed
- Nearly lossless: Llama-2-7B fine-tuning accuracy 55.7% → 55.5%

For our model: stored cross-attn intermediates (12 × [B,T,C] = ~150MB → ~75MB FP8) and segment inputs (48 × [B,T,C] = ~600MB → ~300MB). ~375MB savings total.

Requires custom autograd functions and FP8 quantize/dequantize kernels. RTX 5090 has native FP8 support so the compute cost would be low.

### C. Activation Offloading to CPU
**Effort: Moderate | Memory: ~600MB savings per pass | Speed: Slight overhead**

PyTorch SAC supports `CheckpointPolicy.MUST_CPU_OFFLOAD` — async-offload saved tensors to CPU during forward, prefetch back before backward.

```python
def offload_policy(ctx, op, *args, **kwargs):
    if op in EXPENSIVE_OPS:
        return CheckpointPolicy.MUST_CPU_OFFLOAD
    return CheckpointPolicy.PREFER_RECOMPUTE
```

PCIe 5.0 x16 = 64 GB/s. Each block's saved tensors (~25MB) transfer in ~0.4ms, overlappable with computation. Saves ~600MB GPU memory by parking segment inputs on CPU.

Note: `MUST_CPU_OFFLOAD` may not be available in all PyTorch versions. Check `CheckpointPolicy` enum values.

Best suited for: increasing batch size when VRAM-constrained. Not critical with current 11.5GB headroom.

### D. GACT Adaptive Quantization
**Effort: Very High | Memory: Up to 4x compression | Speed: Moderate overhead**

Reference: [GACT: Activation Compressed Training for Generic Network Architectures](https://proceedings.mlr.press/v162/liu22v/liu22v.pdf)

Adaptively assigns bits per tensor based on gradient sensitivity:
- Cross-entropy inputs: most sensitive, keep at 8 bits
- Intermediate activations: 2-4 bits sufficient
- Average 4 bits/dim achieves lower gradient variance than uniform 8 bits

Combined with gradient checkpointing: quantize segment inputs AND recomputed activations.

For our model: diminishing returns since chunked CE already avoids the big logit tensors (the most sensitive activations). The remaining activations are relatively small.

### E. Megatron Selective Recomputation
**Effort: Moderate | Memory: Targeted savings | Speed: Targeted recompute reduction**

Reference: [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)

Megatron's approach: save Q, K, V projections and attention output, recompute only attention scores/weights from Q, K, V. This targets the O(T^2) attention memory specifically.

For our model with T=1024: attention scores are ~24MB per block (12 heads × 1024^2 × 2 bytes). This is less than the FFN intermediates (~67MB per block). At longer sequence lengths this approach becomes more valuable.

## Decision Matrix

| Technique | Memory Impact | Speed Impact | Effort | When to Use |
|-----------|-------------|-------------|--------|-------------|
| SAC (implemented) | +4.8GB vs full ckpt | -90% recompute | Done | Always (with headroom) |
| Per-block selective | +600MB per pass | -50% recompute | Low | Combine with SAC |
| FP8 compression | -375MB | Neutral | High | VRAM-constrained |
| CPU offloading | -600MB | Slight overhead | Moderate | Batch size increase |
| GACT | Up to -75% | Moderate overhead | Very High | Very large models |
| Megatron selective | Targeted | Targeted | Moderate | Long sequences |
