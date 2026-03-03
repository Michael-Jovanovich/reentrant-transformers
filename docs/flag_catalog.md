# Reentrant Transformer — CLI Flag Catalog

## Quick Start

```bash
# Recommended: use --standard for fresh training on RTX 5090
python -m reentrant_transformers.train_pile --standard

# Resume from checkpoint
python -m reentrant_transformers.train_pile --standard --checkpoint reentrant_step_1000.pt

# Override specific defaults
python -m reentrant_transformers.train_pile --standard --lr 5e-5 --batch_size 3
```

## Preset

| Flag | Description |
|------|-------------|
| `--standard` | Recommended config for RTX 5090 32GB. Sets: batch_size=7, accumulate=140 (1M tok/step), compile, weight-split, max-query-rounds=3 |

Explicit flags override `--standard` defaults. For example, `--standard --accumulate 128` uses 128 instead of 256.

## Core Training

| Flag | Default | Standard | Description |
|------|---------|----------|-------------|
| `--checkpoint PATH` | none | — | Resume from checkpoint file |
| `--batch_size N` | 4 | 7 | Micro-batch size per GPU |
| `--accumulate N` | 32 | 140 | Gradient accumulation steps. Effective batch = batch_size × accumulate |
| `--lr FLOAT` | 1e-4 | 1e-4 | Peak learning rate |
| `--epochs N` | 1 | 1 | Number of epochs over the dataset |

**Tokens per step** = batch_size × accumulate × seq_length (1024). Standard = 1,048,576 (~1M).

## Data

| Flag | Default | Description |
|------|---------|-------------|
| `--pile-dirs DIR [DIR...]` | `D:/pile F:/pile` | Directories containing Pile shards (.jsonl.zst) |
| `--prefetch N` | 32 | Number of batches to prefetch from disk |

## LR Schedule

| Flag | Default | Description |
|------|---------|-------------|
| `--warmup-steps N` | 2000 | Linear warmup steps |
| `--total-steps N` | 100000 | Total steps for cosine decay schedule |
| `--min-lr-ratio FLOAT` | 0.1 | Minimum LR as fraction of peak (cosine decay floor) |

Schedule: linear warmup → cosine decay to `lr × min-lr-ratio`.

## Architecture

| Flag | Default | Standard | Description |
|------|---------|----------|-------------|
| `--cross-attn-interval N` | 2 | 2 | Interleaved cross-attn frequency (0=off, 2=every other block) |
| `--max-query-rounds N` | 0 | 3 | Agentic refinement rounds (0=off). Each round: retro(prev_preds) → refinement(dual-ctx, queries) |
| `--max-correction-iterations N` | 0 | — | Legacy alias → mapped to `--max-query-rounds` |
| `--parallel-blocks` | off | off | Use PaLM-style parallel attention+FFN blocks |

## Optimizations

| Flag | Default | Standard | Description |
|------|---------|----------|-------------|
| `--compile` | off | on | torch.compile on individual blocks. ~3x faster backward. Note: reduces SAC benefit (compiled blocks opaque to SAC policy) |
| `--sac` | off | off | Selective activation checkpointing. Saves matmul outputs, recomputes cheap ops. ~90% less recomputation. Only useful WITHOUT `--compile` (compiled blocks are opaque to SAC) |
| `--weight-split` | off | on | BF16+INT8 ULP weight splitting (FlashOptim-inspired). Saves ~1.5GB parameter VRAM |
| `--no-8bit` | off | off | Force FP32 AdamW instead of bitsandbytes 8-bit. Not recommended (~3GB more optimizer memory) |

## Logging & Monitoring

| Flag | Default | Description |
|------|---------|-------------|
| `--log-interval N` | 10 | Print training metrics every N steps |
| `--save-interval N` | 1000 | Save checkpoint every N steps |
| `--no-monitor` | off | Disable Tkinter GUI monitor |
| `--debug-memory` | off | Print VRAM allocation each step |

## Runtime Control (during training)

Not flags — file-based commands checked after every optimizer step:

| File | Content | Action |
|------|---------|--------|
| `training_control.json` | `{"command": "save"}` | Save checkpoint, continue training |
| `training_control.json` | `{"command": "stop_and_save"}` | Save checkpoint and stop |
| `stop_training` | (any content / touch) | Stop training (no save) |

## Memory Budget (RTX 5090 32GB, --standard)

| Component | VRAM |
|-----------|------|
| Model parameters (BF16+INT8 with weight-split) | ~4.65GB |
| 8-bit optimizer states | ~1.6GB |
| Activations (SAC, 1 pass) | ~5.4GB |
| Gradient checkpointing overhead | ~0.6GB |
| Gradients (BF16) | ~3.1GB |
| Working memory + fragmentation | ~4GB |
| **Peak estimate** | **~20GB** |
| **Headroom** | **~12GB** |
