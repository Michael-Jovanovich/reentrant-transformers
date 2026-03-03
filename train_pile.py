"""Training script for Reentrant Transformer on The Pile.

Reentrant architecture: three token-based passes through 48 shared blocks.
All passes start from token embeddings. Modern backbone: GQA, RoPE, SwiGLU,
sliding window attention, post-norm + QK-norm. Three-phase backward.

Memory management:
- Never materialize [B,T,V] softmax — use CE+exp pattern
- Single cross_entropy per logical computation, derive warmth/confidence via .detach()
- Extract-then-free: argmax from logits before deleting (~820MB)
- gc.collect() once per save, not per micro-batch
- .item() BEFORE .backward() to avoid cudaStreamSynchronize stalls
- 3-phase backward: fwd → retro → corr+err_pred (one block graph at a time)

Usage:
    # Fresh start
    python -m reentrant_transformers.train_pile --accumulate 32

    # Resume from checkpoint
    python -m reentrant_transformers.train_pile --checkpoint reentrant_step_1000.pt --accumulate 32

    # With torch.compile
    python -m reentrant_transformers.train_pile --accumulate 32 --compile
"""
import argparse
import collections
import gc
import io
import json
import math
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path
from typing import Generator

# Unbuffered output for real-time logging
sys.stdout.reconfigure(line_buffering=True)

# Reduce GPU memory fragmentation
os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.nn as nn
import torch.nn.functional as F

# tiktoken for tokenization
try:
    import tiktoken
    TOKENIZER = tiktoken.get_encoding("cl100k_base")
    VOCAB_SIZE = TOKENIZER.n_vocab  # 100256
    print(f"Using tiktoken cl100k_base (vocab_size={VOCAB_SIZE})")
except ImportError:
    print("ERROR: tiktoken not installed. Run: pip install tiktoken")
    sys.exit(1)

# zstandard for Pile decompression
try:
    import zstandard as zstd
    print("Using zstandard for Pile decompression")
except ImportError:
    print("ERROR: zstandard not installed. Run: pip install zstandard")
    sys.exit(1)

# Handle PyTorch version differences for AMP
if hasattr(torch.amp, 'autocast'):
    from torch.amp import autocast as _autocast
    from torch.amp import GradScaler
    def autocast(enabled=True):
        return _autocast('cuda', dtype=torch.bfloat16, enabled=enabled)
else:
    from torch.cuda.amp import GradScaler, autocast as _autocast
    def autocast(enabled=True):
        return _autocast(enabled=enabled, dtype=torch.bfloat16)

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from reentrant_transformers.config import ReentrantConfig
from reentrant_transformers.model import ReentrantTransformer, Direction
from reentrant_transformers.weight_split import WeightSplitManager

# Optional: 8-bit optimizer
try:
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    HAS_BNB = False

LN2 = math.log(2)

# ============================================================================
# Chunked Cross-Entropy — avoids materializing [B*T, V] logits (~1.2GB)
# ============================================================================

def chunked_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 256,
    z_loss_coeff: float = 0.0,
    soft_alt_weights: torch.Tensor = None,
    soft_alt_indices: torch.Tensor = None,
    reduction: str = 'mean',
) -> torch.Tensor:
    """Compute cross-entropy loss without materializing full [B*T, V] logits.

    Processes sequence in chunks through the output projection, computing
    CE per chunk. Same gradients, ~1GB less peak VRAM.

    Args:
        hidden: [B*T, C] or [N, C] pre-output-head hidden states
        weight: [V, C] output projection weight matrix
        targets: [B*T] or [N] target token IDs
        chunk_size: tokens per chunk (256 = ~150MB logits vs 1.2GB full)
        z_loss_coeff: if > 0, add z-loss (logit regularization)
        soft_alt_weights: [B*T, K] soft CE alternative weights (None = hard CE)
        soft_alt_indices: [B*T, K] soft CE alternative token indices
        reduction: 'mean' or 'none'
    """
    N, C = hidden.shape
    total_loss = torch.tensor(0.0, device=hidden.device, dtype=torch.float32)
    total_z_loss = torch.tensor(0.0, device=hidden.device, dtype=torch.float32)

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        chunk_h = hidden[start:end]
        chunk_logits = F.linear(chunk_h, weight)  # [chunk, V]
        chunk_targets = targets[start:end]

        if soft_alt_weights is not None:
            # Soft CE: 85% correct + 15% alternatives
            chunk_lse = torch.logsumexp(chunk_logits, dim=-1)
            chunk_correct_lp = chunk_logits.gather(-1, chunk_targets.unsqueeze(-1)).squeeze(-1) - chunk_lse
            chunk_alt_lps = chunk_logits.gather(-1, soft_alt_indices[start:end]) - chunk_lse.unsqueeze(-1)
            chunk_loss = -(0.85 * chunk_correct_lp + (soft_alt_weights[start:end] * chunk_alt_lps).sum(dim=-1))
            if z_loss_coeff > 0:
                total_z_loss = total_z_loss + z_loss_coeff * chunk_lse.pow(2).sum()
            del chunk_lse, chunk_correct_lp, chunk_alt_lps
        else:
            # Hard CE
            chunk_loss = F.cross_entropy(chunk_logits, chunk_targets, reduction='none')
            if z_loss_coeff > 0:
                chunk_lse = torch.logsumexp(chunk_logits, dim=-1)
                total_z_loss = total_z_loss + z_loss_coeff * chunk_lse.pow(2).sum()
                del chunk_lse

        total_loss = total_loss + chunk_loss.sum()
        del chunk_logits, chunk_loss

    if reduction == 'mean':
        total_loss = total_loss / N
        total_z_loss = total_z_loss / N

    return total_loss + total_z_loss


def chunked_predictions(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Argmax predictions without materializing full [B*T, V] logits."""
    N = hidden.shape[0]
    preds = torch.empty(N, dtype=torch.int32, device=hidden.device)
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        chunk_logits = F.linear(hidden[start:end], weight)
        preds[start:end] = chunk_logits.argmax(dim=-1).to(torch.int32)
        del chunk_logits
    return preds


def chunked_soft_targets(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets_flat: torch.Tensor,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build soft CE targets (top-k alternatives) without full logits."""
    N = hidden.shape[0]
    alt_weights = torch.empty(N, 10, device=hidden.device, dtype=torch.float32)
    alt_indices = torch.empty(N, 10, device=hidden.device, dtype=torch.int64)
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        chunk_logits = F.linear(hidden[start:end], weight)
        top_logits, top_idx = chunk_logits.topk(10, dim=-1)
        top_probs = F.softmax(top_logits, dim=-1)
        is_correct = (top_idx == targets_flat[start:end].unsqueeze(-1))
        aprobs = top_probs.masked_fill(is_correct, 0.0)
        asum = aprobs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        alt_weights[start:end] = (aprobs / asum) * 0.15
        alt_indices[start:end] = top_idx
        del chunk_logits, top_logits, top_idx, top_probs, is_correct, aprobs, asum
    return alt_weights, alt_indices


def chunked_target_probs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets_flat: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Get per-token target probabilities without full logits."""
    N = hidden.shape[0]
    probs = torch.empty(N, device=hidden.device, dtype=torch.float32)
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        chunk_logits = F.linear(hidden[start:end], weight)
        chunk_ce = F.cross_entropy(chunk_logits, targets_flat[start:end], reduction='none')
        probs[start:end] = torch.exp(-chunk_ce.float())
        del chunk_logits, chunk_ce
    return probs


def _all_named_params(model, multi_heads):
    """Yield (name, param) for model + MTP heads."""
    yield from model.named_parameters()
    for name, param in multi_heads.named_parameters():
        yield (f'mtp.{name}', param)


def _save_8bit_optimizer_state(optimizer, model, multi_heads):
    """Save 8-bit AdamW state directly, preserving uint8 quantization.

    PyTorch's state_dict() de-quantizes uint8 → fp32 (4x VRAM).
    This saves raw state tensors as-is (uint8 + qmaps + absmax).
    """
    opt_state = {}
    for name, param in _all_named_params(model, multi_heads):
        if param in optimizer.state and optimizer.state[param]:
            state = optimizer.state[param]
            opt_state[name] = {k: v.cpu() if isinstance(v, torch.Tensor) else v
                               for k, v in state.items()}
    return opt_state


def _load_8bit_optimizer_state(optimizer, model, multi_heads, saved_state):
    """Restore 8-bit optimizer state by matching parameter names."""
    device = next(model.parameters()).device
    loaded = 0
    for name, param in _all_named_params(model, multi_heads):
        if name in saved_state:
            state = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in saved_state[name].items()}
            optimizer.state[param] = state
            loaded += 1
    return loaded


def _build_checkpoint(model, optimizer, scaler, multi_heads, config, epoch, global_step, total_time, halt_predictor=None):
    """Build checkpoint dict with 8-bit optimizer state preserved."""
    ckpt = {
        'model_state_dict': model.state_dict(),
        'optimizer_8bit_state': _save_8bit_optimizer_state(optimizer, model, multi_heads),
        'scaler_state_dict': scaler.state_dict(),
        'multi_heads_state_dict': multi_heads.state_dict(),
        'active_horizon': multi_heads.active_horizon,
        'config': config,
        'epoch': epoch,
        'global_step': global_step,
        'total_training_time': total_time,
    }
    if halt_predictor is not None:
        ckpt['halt_predictor_state_dict'] = halt_predictor.state_dict()
        ckpt['halt_predictor_buffer'] = list(halt_predictor.experience_buffer)
        ckpt['halt_predictor_halts'] = halt_predictor.total_halts
    return ckpt


# ============================================================================
# Multi-Token Prediction Heads
# ============================================================================

class MultiTokenHeads(nn.Module):
    """Additional prediction heads for multi-token prediction.

    Each head predicts a different horizon (+2, +3, +4, etc.)
    Head +1 uses the model's built-in output layer.
    New heads initialized from the model's output layer weights.
    """

    def __init__(self, embed_dim: int, vocab_size: int, max_horizon: int = 8,
                 device: str = "cuda", output_weight: torch.Tensor = None):
        super().__init__()
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        self.max_horizon = max_horizon
        self.device = device
        self.heads = nn.ModuleDict()
        self.active_horizon = 1
        self._output_weight = output_weight

    def set_output_weight(self, weight: torch.Tensor):
        self._output_weight = weight.detach().clone()

    def ensure_head(self, horizon: int, device=None):
        key = str(horizon)
        if key not in self.heads and horizon >= 2:
            head = nn.Linear(self.embed_dim, self.vocab_size, bias=False)
            if self._output_weight is not None:
                head.weight.data.copy_(self._output_weight)
                print(f"  Created prediction head for horizon +{horizon} (init from output layer)")
            else:
                nn.init.normal_(head.weight, mean=0.0, std=0.02)
                print(f"  Created prediction head for horizon +{horizon} (random init)")
            # Resolve device: prefer explicit arg > existing params > fallback
            if device is None:
                try:
                    device = next(self.parameters()).device
                except StopIteration:
                    device = "cuda" if torch.cuda.is_available() else "cpu"
            self.heads[key] = head.to(device)

    def get_logits(self, hidden: torch.Tensor, horizon: int) -> torch.Tensor:
        if horizon == 1:
            raise ValueError("Use model's output layer for horizon 1")
        self.ensure_head(horizon, device=hidden.device)
        return self.heads[str(horizon)](hidden)

    def set_horizon(self, h: int):
        h = min(h, self.max_horizon)
        for i in range(2, h + 1):
            self.ensure_head(i)
        self.active_horizon = h


# ============================================================================
# Pile Data Loading
# ============================================================================

class PileTokenReader:
    """Streaming reader for The Pile with tiktoken tokenization."""

    SEPARATOR = TOKENIZER.encode("\n\n", allowed_special="all")

    def __init__(self, pile_dirs: list[str] = None, shuffle_files: bool = True):
        if pile_dirs is None:
            pile_dirs = ["D:/pile", "F:/pile"]
        self.pile_dirs = [Path(d) for d in pile_dirs]
        self.shuffle_files = shuffle_files
        self._files = self._find_files()
        print(f"PileTokenReader initialized with {len(self._files)} files")

    def _find_files(self) -> list[Path]:
        all_files = []
        for pile_dir in self.pile_dirs:
            if not pile_dir.exists():
                print(f"Warning: {pile_dir} does not exist, skipping")
                continue
            train_dir = pile_dir / "train"
            if train_dir.exists():
                files = list(train_dir.glob("*.jsonl.zst"))
            else:
                files = [f for f in pile_dir.glob("*.jsonl.zst")
                        if "val" not in f.name and "test" not in f.name]
            all_files.extend(files)
            print(f"Found {len(files)} files in {pile_dir}")
        all_files = sorted(all_files, key=lambda f: f.name)
        print(f"Total: {len(all_files)} Pile files")
        return all_files

    def _stream_lines(self, filepath: Path) -> Generator[str, None, None]:
        dctx = zstd.ZstdDecompressor()
        with open(filepath, 'rb') as fh:
            reader = dctx.stream_reader(fh)
            text_reader = io.TextIOWrapper(reader, encoding='utf-8', errors='replace')
            for line in text_reader:
                line = line.strip()
                if line:
                    yield line

    def token_stream(self, seq_length: int = 1024) -> Generator[torch.Tensor, None, None]:
        token_buffer = []
        files = list(self._files)
        if self.shuffle_files:
            random.shuffle(files)

        for filepath in files:
            print(f"  Reading {filepath.name}...", flush=True)
            doc_count = 0
            try:
                for line in self._stream_lines(filepath):
                    try:
                        doc = json.loads(line)
                        text = doc.get('text', '')
                        if not text:
                            continue
                        doc_count += 1
                        if len(text) > 100000:
                            text = text[:100000]
                        tokens = TOKENIZER.encode(text, allowed_special="all")
                        token_buffer.extend(tokens)
                        token_buffer.extend(self.SEPARATOR)
                        while len(token_buffer) >= seq_length:
                            seq = token_buffer[:seq_length]
                            token_buffer = token_buffer[seq_length:]
                            yield torch.tensor(seq, dtype=torch.long)
                        if doc_count % 10000 == 0:
                            print(f"    {doc_count} docs processed...", flush=True)
                    except (json.JSONDecodeError, Exception):
                        continue
                print(f"    Done: {doc_count} docs from {filepath.name}", flush=True)
            except Exception as e:
                print(f"  Error reading {filepath.name}: {e}")
                continue


class PrefetchingPileLoader:
    """Pile dataloader with background prefetching."""

    def __init__(self, pile_dirs=None, seq_length=1024, batch_size=8,
                 prefetch_batches=100, device="cuda"):
        self.reader = PileTokenReader(pile_dirs=pile_dirs)
        self.seq_length = seq_length
        self.batch_size = batch_size
        self.prefetch_batches = prefetch_batches
        self.device = device
        self.buffer = queue.Queue(maxsize=prefetch_batches)
        self.stop_event = threading.Event()
        self.worker_thread = None

    def _worker(self):
        batch = []
        for seq in self.reader.token_stream(self.seq_length):
            if self.stop_event.is_set():
                break
            batch.append(seq)
            if len(batch) >= self.batch_size:
                tensor_batch = torch.stack(batch)
                batch = []
                while not self.stop_event.is_set():
                    try:
                        self.buffer.put(tensor_batch, timeout=1.0)
                        break
                    except queue.Full:
                        continue
        self.buffer.put(None)

    def start(self):
        self.stop_event.clear()
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()
        print(f"Pile loader started (prefetch={self.prefetch_batches})")

    def stop(self):
        self.stop_event.set()
        if self.worker_thread:
            self.worker_thread.join(timeout=5.0)

    def __iter__(self):
        return self

    def __next__(self) -> torch.Tensor:
        try:
            batch = self.buffer.get(timeout=120.0)
        except queue.Empty:
            print("WARNING: Data loader timed out")
            raise StopIteration
        if batch is None:
            raise StopIteration
        return batch

    def qsize(self) -> int:
        return self.buffer.qsize()


# ============================================================================
# Stop signal
# ============================================================================

def check_control_commands() -> tuple[bool, bool]:
    """Check for control commands via training_control.json.

    Returns (stop_requested, save_requested).
    Commands:
      - 'stop_and_save': stop training and save checkpoint
      - 'save': save checkpoint and continue training
    """
    stop = False
    save = False
    control_file = Path("training_control.json")
    if control_file.exists():
        try:
            data = json.loads(control_file.read_text())
            cmd = data.get('command', '')
            control_file.unlink()
            if cmd == 'stop_and_save':
                stop = True
            elif cmd == 'save':
                save = True
        except (json.JSONDecodeError, KeyError, OSError):
            pass
    # Manual fallback: touch stop_training
    stop_file = Path("stop_training")
    if stop_file.exists():
        stop_file.unlink()
        stop = True
    return stop, save


def check_stop_requested() -> bool:
    """Legacy wrapper — check if stop was requested."""
    stop, _ = check_control_commands()
    return stop


# ============================================================================
# Loss Computation — 3-phase backward
# ============================================================================

def compute_loss(
    model: ReentrantTransformer,
    batch: torch.Tensor,
    device: str,
    scaler: GradScaler,
    optimizer: torch.optim.Optimizer,
    accumulate: int,
    use_amp: bool = True,
    multi_heads: MultiTokenHeads = None,
    compute_detailed_metrics: bool = False,
    collect_metrics: bool = True,
    halt_predictor=None,
) -> dict | None:
    """Compute Reentrant Transformer loss with 3-phase backward.

    Three passes through shared blocks:
    1. Forward: causal prediction + fwd state vector generation
    2. Retro: anti-causal validation + retro state vector generation
    3. Correction: bidirectional with state prefix + cross-attention

    3-phase backward (one block graph alive at a time):
      Phase 1: fwd_loss.backward() — frees forward block graph
      Phase 2: retro_loss.backward() — frees retro block graph
      Phase 3: (corr_loss + err_pred_loss + corr_err_loss).backward() — frees correction graph
    """
    batch = batch.to(device)
    inputs = batch[:, :-1].contiguous()
    targets = batch[:, 1:].contiguous()
    del batch
    vocab_size = model.config.vocab_size
    B, T = targets.shape
    output_weight = model.output.weight  # [V, C] — shared ref, not a copy

    targets_flat = targets.reshape(-1)
    inputs_flat = inputs.reshape(-1)

    metrics = {}
    active_horizon = multi_heads.active_horizon if multi_heads else 1

    # ===== Pass 1: Forward =====
    with autocast(enabled=use_amp):
        fwd_out = model.forward_pass(inputs)
        fwd_intermediates = fwd_out.intermediates

    # Save forward hidden BEFORE backward (detached — no graph dependency)
    fwd_hidden = fwd_out.hidden.detach()  # [B, T, C] for cross-attn + err_pred + MTP

    # Extract predictions and build soft targets using chunked ops (no full [B*T, V] logits)
    with torch.no_grad():
        fwd_hidden_normed = model.ln_f(fwd_hidden)  # detached, safe
        fwd_hidden_flat = fwd_hidden_normed.reshape(-1, fwd_hidden_normed.shape[-1])
        fwd_preds = chunked_predictions(fwd_hidden_flat, output_weight).reshape(B, T)
        fwd_correct_mask = (fwd_preds == targets)
        if collect_metrics:
            fwd_target_probs = chunked_target_probs(
                fwd_hidden_flat, output_weight, targets_flat).reshape(B, T)

        # Build soft targets: 85% correct, 15% among fwd's top-9 alternatives
        corr_soft_alt_weights, corr_soft_alt_indices = chunked_soft_targets(
            fwd_hidden_flat, output_weight, targets_flat)
        del fwd_hidden_flat, fwd_hidden_normed

    # Z-loss coefficient: prevents logit explosion (OLMo 3)
    Z_LOSS_COEFF = 1e-5

    # Forward loss metric (soft CE — same as correction for fair delta)
    if collect_metrics:
        with torch.no_grad():
            fwd_hidden_flat_m = model.ln_f(fwd_hidden).reshape(-1, fwd_hidden.shape[-1])
            metrics['fwd_loss'] = chunked_cross_entropy(
                fwd_hidden_flat_m, output_weight, targets_flat,
                z_loss_coeff=Z_LOSS_COEFF,
                soft_alt_weights=corr_soft_alt_weights,
                soft_alt_indices=corr_soft_alt_indices,
            ).item()
            del fwd_hidden_flat_m

    # ===== Phase 1: Forward backward — chunked CE, never materializes [B*T, V] =====
    with autocast(enabled=use_amp):
        # ln_f on the GRAPH-connected hidden (fwd_out.hidden, not fwd_hidden which is detached)
        fwd_hidden_normed_grad = model.ln_f(fwd_out.hidden).reshape(-1, fwd_out.hidden.shape[-1])
        fwd_loss = chunked_cross_entropy(
            fwd_hidden_normed_grad, output_weight, targets_flat,
            z_loss_coeff=Z_LOSS_COEFF,
            soft_alt_weights=corr_soft_alt_weights,
            soft_alt_indices=corr_soft_alt_indices,
        )
        del fwd_hidden_normed_grad

    scaler.scale(fwd_loss / accumulate).backward()
    del fwd_out, fwd_loss
    # Forward block graph now freed — MTP runs with much less VRAM pressure

    # Generate forward agentic queries (ON GRAPH — correction backward trains agentic_query)
    config = model.config
    max_query_rounds = getattr(config, 'max_query_rounds', 0)
    max_queries = getattr(config, 'max_queries_per_round', 128)
    fwd_queries = None
    fwd_error_indices = None
    fwd_query_valid = None
    if max_query_rounds > 0:
        # Use predicted error positions (not oracle) — matches inference conditions.
        # Error predictor is trained every step, so predictions improve over time.
        with torch.no_grad(), autocast(enabled=use_amp):
            fwd_err_probs = torch.sigmoid(model.error_predictor(fwd_hidden).squeeze(-1))
            fwd_predicted_error_mask = (fwd_err_probs > 0.5)
            del fwd_err_probs
        fwd_error_indices, fwd_query_valid = model.select_error_positions(fwd_predicted_error_mask, max_queries)
        del fwd_predicted_error_mask
        fwd_queries = model.agentic_query(
            fwd_hidden, fwd_error_indices, fwd_query_valid,
            fwd_hidden, fwd_hidden)  # only fwd context available

    # ===== MTP Forward (after fwd graph freed — uses detached hidden) =====
    mtp_fwd_preds = {}
    if active_horizon > 1:
        for h in range(2, active_horizon + 1):
            shift = h - 1
            if T > shift:
                multi_heads.ensure_head(h, device=fwd_hidden.device)
                h_weight = multi_heads.heads[str(h)].weight  # [V, C]
                h_input = model.ln_f(fwd_hidden[:, :-shift, :]).detach()
                h_targets = targets[:, shift:]
                h_targets_flat = h_targets.reshape(-1)
                if collect_metrics:
                    with torch.no_grad():
                        h_input_flat = h_input.reshape(-1, h_input.shape[-1])
                        h_fwd_preds = chunked_predictions(h_input_flat, h_weight)
                        h_fwd_preds = h_fwd_preds.reshape(B, T - shift)
                        h_fwd_correct = (h_fwd_preds == h_targets).float()
                        metrics[f'h{h}_fwd_acc'] = h_fwd_correct.mean().item()
                        mtp_fwd_preds[h] = (h_fwd_preds, h_fwd_correct, h_targets)
                        del h_input_flat
                with autocast(enabled=use_amp):
                    h_input_flat_grad = h_input.reshape(-1, h_input.shape[-1])
                    h_loss = chunked_cross_entropy(h_input_flat_grad, h_weight, h_targets_flat)
                    del h_input_flat_grad
                if collect_metrics:
                    metrics[f'h{h}_fwd_loss'] = h_loss.item()
                del h_input
                scaler.scale(h_loss / accumulate).backward()
                del h_loss
    # ===== Pass 2: Retrodiction =====
    with autocast(enabled=use_amp):
        retro_out = model.retro_pass(fwd_preds.long())
        retro_hidden = retro_out.hidden
        retro_intermediates = retro_out.intermediates

        # Chunked masked CE — retro predicts inputs, masked to fwd-correct tokens
        # Uses hidden_graph (on-graph) for backward, never materializes [B*T, V]
        correct_float = fwd_correct_mask.float()
        retro_h_graph = model.ln_f(retro_out.hidden_graph)
        N_retro = B * T
        retro_h_flat = retro_h_graph.reshape(-1, retro_h_graph.shape[-1])
        # Masked retro loss: chunked per-token CE, weighted by correct_float
        correct_flat = correct_float.reshape(-1)
        retro_loss_sum = torch.tensor(0.0, device=retro_h_flat.device, dtype=torch.float32)
        retro_z_sum = torch.tensor(0.0, device=retro_h_flat.device, dtype=torch.float32)
        chunk_size = 256
        for cs in range(0, N_retro, chunk_size):
            ce = min(cs + chunk_size, N_retro)
            ch_logits = F.linear(retro_h_flat[cs:ce], output_weight)
            ch_ce = F.cross_entropy(ch_logits, inputs_flat[cs:ce], reduction='none')
            retro_loss_sum = retro_loss_sum + (ch_ce * correct_flat[cs:ce]).sum()
            ch_lse = torch.logsumexp(ch_logits, dim=-1)
            retro_z_sum = retro_z_sum + Z_LOSS_COEFF * ch_lse.pow(2).sum()
            del ch_logits, ch_ce, ch_lse
        retro_loss = retro_loss_sum / correct_flat.sum().clamp(min=1.0) + retro_z_sum / N_retro
        del retro_h_graph, retro_h_flat, correct_flat, retro_loss_sum, retro_z_sum, retro_out

    if collect_metrics:
        metrics['retro_loss'] = retro_loss.item()
        retro_n_correct = correct_float.sum()

    # ===== Phase 2: Retro backward =====
    scaler.scale(retro_loss / accumulate).backward()
    del retro_loss, correct_float

    # Generate retro agentic queries (ON GRAPH — correction backward trains agentic_query)
    retro_queries = None
    if max_query_rounds > 0:
        retro_queries = model.agentic_query(
            retro_hidden, fwd_error_indices, fwd_query_valid,
            fwd_hidden, retro_hidden)

    # ===== Error Prediction (forward) =====
    with autocast(enabled=use_amp):
        err_pred_logits = model.error_predictor(fwd_hidden)
        err_pred_target = (fwd_preds != targets).float().unsqueeze(-1)
        err_pred_loss = F.binary_cross_entropy_with_logits(err_pred_logits, err_pred_target)

    if collect_metrics:
        metrics['err_pred_loss'] = err_pred_loss.item()
        with torch.no_grad():
            fwd_err_pred = (torch.sigmoid(err_pred_logits.detach()) > 0.5).float()
            metrics['gate_acc'] = (fwd_err_pred == err_pred_target).float().mean().item()
            del fwd_err_pred
    del err_pred_logits, err_pred_target

    # ===== Pass 3: Correction =====

    # Self-interrogation: predictions as lens into hidden states
    # Created just before correction to minimize graph lifetime in VRAM
    fwd_pred_embeds = model.token_embed(fwd_preds.long()).detach()
    fwd_state_vecs = model.fwd_interrogator(fwd_hidden, fwd_pred_embeds)
    retro_state_vecs = model.retro_interrogator(retro_hidden, fwd_pred_embeds)
    del fwd_pred_embeds

    # Build query context for final cross-attn (combines fwd + retro queries)
    query_context = None
    query_positions = None
    if fwd_queries is not None and retro_queries is not None:
        query_context = torch.cat([fwd_queries, retro_queries], dim=1)  # [B, 2K, C]
        query_positions = torch.cat([fwd_error_indices, fwd_error_indices], dim=1)

    with autocast(enabled=use_amp):
        corr_hidden, corr_intermediates = model.correction_pass(
            inputs, fwd_state_vecs, retro_state_vecs,
            fwd_hidden, retro_hidden,
            fwd_intermediates, retro_intermediates,
            iteration_idx=0,
            query_context=query_context,
            query_positions=query_positions,
        )
        if max_query_rounds == 0:
            del fwd_intermediates, retro_intermediates

        # Soft correction loss — chunked CE, never materializes [B*T, V]
        corr_h_normed = model.ln_f(corr_hidden).reshape(-1, corr_hidden.shape[-1])
        corr_loss = chunked_cross_entropy(
            corr_h_normed, output_weight, targets_flat,
            z_loss_coeff=Z_LOSS_COEFF,
            soft_alt_weights=corr_soft_alt_weights,
            soft_alt_indices=corr_soft_alt_indices,
        )
        del corr_h_normed
        if max_query_rounds == 0:
            del corr_soft_alt_weights, corr_soft_alt_indices

    if collect_metrics:
        metrics['corr_loss'] = corr_loss.item()

    # Save corr_hidden detached for MTP, refinement, and retro boost
    corr_hidden_detached = corr_hidden.detach()
    corr_hidden_for_mtp = corr_hidden_detached if active_horizon > 1 else None
    corr_hidden_for_iter = corr_hidden_detached if max_query_rounds > 0 else None

    # Extract predictions (always needed for retro boost + metrics)
    with torch.no_grad():
        corr_h_flat = model.ln_f(corr_hidden_detached).reshape(-1, corr_hidden_detached.shape[-1])
        corrected_preds = chunked_predictions(corr_h_flat, output_weight).reshape(B, T)
        if collect_metrics and compute_detailed_metrics:
            corr_target_probs = chunked_target_probs(
                corr_h_flat, output_weight, targets_flat).reshape(B, T)
        del corr_h_flat
    del corr_hidden  # free on-graph hidden before backward

    # ===== Correction error prediction (on correction output) =====
    with autocast(enabled=use_amp):
        corr_err_logits = model.error_predictor(corr_hidden_detached)
        corr_err_target = (corrected_preds != targets).float().unsqueeze(-1)
        corr_err_loss = F.binary_cross_entropy_with_logits(corr_err_logits, corr_err_target)
        del corr_err_logits, corr_err_target

    # ===== Phase 3: Correction + error prediction backward (frees correction + query graphs) =====
    scaler.scale((corr_loss + err_pred_loss + corr_err_loss) / accumulate).backward()
    del corr_err_loss


    # ===== Retro Boost: train retro on correction-improved positions =====
    corr_improved_mask = (corrected_preds == targets) & (~fwd_correct_mask)
    n_improved = corr_improved_mask.sum().item()

    if n_improved > 0:
        with autocast(enabled=use_amp):
            with torch.no_grad():
                old_embed = model.token_embed(fwd_preds.long()).detach()
                new_embed = model.token_embed(corrected_preds.long()).detach()
            # retro_update.proj gets gradients; retro_hidden is detached leaf
            boosted_retro = model.retro_update(
                retro_hidden, old_embed, new_embed, corr_improved_mask)
            del old_embed, new_embed

            expanded_mask = (fwd_correct_mask | corr_improved_mask).float()
            boosted_normed = model.ln_f(boosted_retro).reshape(-1, boosted_retro.shape[-1])
            expanded_flat = expanded_mask.reshape(-1)
            del boosted_retro

            boost_loss_sum = torch.tensor(0.0, device=boosted_normed.device, dtype=torch.float32)
            boost_z_sum = torch.tensor(0.0, device=boosted_normed.device, dtype=torch.float32)
            boost_chunk = 256
            for cs in range(0, B * T, boost_chunk):
                ce_end = min(cs + boost_chunk, B * T)
                ch_logits = F.linear(boosted_normed[cs:ce_end], output_weight)
                ch_ce = F.cross_entropy(ch_logits, inputs_flat[cs:ce_end], reduction='none')
                boost_loss_sum = boost_loss_sum + (ch_ce * expanded_flat[cs:ce_end]).sum()
                ch_lse = torch.logsumexp(ch_logits, dim=-1)
                boost_z_sum = boost_z_sum + Z_LOSS_COEFF * ch_lse.pow(2).sum()
                del ch_logits, ch_ce, ch_lse
            retro_boost_loss = boost_loss_sum / expanded_flat.sum().clamp(min=1.0) + boost_z_sum / (B * T)
            del boosted_normed, expanded_flat, boost_loss_sum, boost_z_sum, expanded_mask

        if collect_metrics:
            metrics['retro_boost_loss'] = retro_boost_loss.item()
            metrics['n_corr_improved'] = n_improved

        scaler.scale(retro_boost_loss / accumulate).backward()
        del retro_boost_loss
    else:
        if collect_metrics:
            metrics['n_corr_improved'] = 0
    del corr_improved_mask

    # FREE consumed fwd/retro data (retro boost is done, retro_hidden no longer needed)
    if max_query_rounds > 0:
        del fwd_intermediates, retro_intermediates
        del fwd_queries, retro_queries, query_context, query_positions
        del fwd_error_indices, fwd_query_valid
        del fwd_hidden
        del retro_hidden  # freed after retro boost

    # ===== MTP Correction (after correction graph freed — chunked CE) =====
    if active_horizon > 1:
        for h in range(2, active_horizon + 1):
            shift = h - 1
            if T > shift:
                multi_heads.ensure_head(h, device=corr_hidden_for_mtp.device)
                h_weight = multi_heads.heads[str(h)].weight
                h_input = model.ln_f(corr_hidden_for_mtp[:, :-shift, :]).detach()
                h_targets = targets[:, shift:]
                h_targets_flat = h_targets.reshape(-1)
                if collect_metrics:
                    with torch.no_grad():
                        h_input_flat = h_input.reshape(-1, h_input.shape[-1])
                        h_corr_preds = chunked_predictions(h_input_flat, h_weight).reshape(B, T - shift)
                        h_corr_correct = (h_corr_preds == h_targets).float()
                        metrics[f'h{h}_corr_acc'] = h_corr_correct.mean().item()
                        if h in mtp_fwd_preds:
                            _, h_fwd_correct, _ = mtp_fwd_preds[h]
                            h_win = (h_corr_correct > h_fwd_correct).float()
                            h_harm = (h_fwd_correct > h_corr_correct).float()
                            metrics[f'h{h}_win'] = h_win.mean().item()
                            metrics[f'h{h}_harm'] = h_harm.mean().item()
                            del h_fwd_correct, h_win, h_harm
                        del h_corr_preds, h_corr_correct, h_input_flat
                with autocast(enabled=use_amp):
                    h_input_flat_grad = h_input.reshape(-1, h_input.shape[-1])
                    h_loss = chunked_cross_entropy(h_input_flat_grad, h_weight, h_targets_flat)
                    del h_input_flat_grad
                if collect_metrics:
                    metrics[f'h{h}_corr_loss'] = h_loss.item()
                del h_input
                scaler.scale(h_loss / accumulate).backward()
                del h_loss
    del corr_hidden_for_mtp, mtp_fwd_preds

    # ===== Refinement: Rich Iterative Chain with Agentic Queries + Full Dual-Context =====
    iter_metrics_list = []
    if max_query_rounds > 0 and corr_hidden_for_iter is not None:
        # fwd/retro state_vecs graph was freed by corr_loss.backward(), just data now
        del fwd_state_vecs, retro_state_vecs
        if collect_metrics and 'corr_loss' in metrics:
            std_corr_bpt = metrics['corr_loss'] / LN2
            std_fwd_bpt = metrics['fwd_loss'] / LN2
        else:
            std_corr_bpt = std_fwd_bpt = 0.0
        prev_bpt = std_corr_bpt

        # Fresh retro on correction predictions (no_grad — just for context)
        with torch.no_grad(), autocast(enabled=use_amp):
            corr_retro_out = model.retro_pass(corrected_preds.long())
        corr_retro_hidden = corr_retro_out.hidden
        corr_retro_intermediates = corr_retro_out.intermediates
        del corr_retro_out

        # Generate correction queries (ON GRAPH — iter1 backward trains agentic_query)
        # Use predicted error positions — matches inference (no oracle)
        with torch.no_grad(), autocast(enabled=use_amp):
            corr_err_probs = torch.sigmoid(model.error_predictor(corr_hidden_for_iter).squeeze(-1))
            corr_predicted_error_mask = (corr_err_probs > 0.5)
            del corr_err_probs
        corr_error_indices, corr_query_valid = model.select_error_positions(corr_predicted_error_mask, max_queries)
        del corr_predicted_error_mask
        corr_queries = model.agentic_query(
            corr_hidden_for_iter, corr_error_indices, corr_query_valid,
            corr_hidden_for_iter, corr_retro_hidden)
        corr_retro_queries = model.agentic_query(
            corr_retro_hidden, corr_error_indices, corr_query_valid,
            corr_hidden_for_iter, corr_retro_hidden)

        # Initialize chain state for iterative refinement
        prev_hidden = corr_hidden_for_iter
        prev_intermediates = corr_intermediates
        prev_retro_hidden = corr_retro_hidden
        prev_retro_intermediates = corr_retro_intermediates
        prev_preds = corrected_preds
        prev_queries = torch.cat([corr_queries, corr_retro_queries], dim=1)
        prev_query_positions = torch.cat([corr_error_indices, corr_error_indices], dim=1)
        del corr_queries, corr_retro_queries, corr_error_indices, corr_query_valid

        for round_idx in range(max_query_rounds):
            # Early halt: if error predictor says almost nothing is wrong, stop
            with torch.no_grad(), autocast(enabled=use_amp):
                err_probs = torch.sigmoid(model.error_predictor(prev_hidden).squeeze(-1))
            if (err_probs > 0.5).float().mean() < 0.01:
                del err_probs
                break
            del err_probs

            # Re-extract BOTH state vec sets with current predictions (no_grad)
            round_pred_embeds = model.token_embed(prev_preds.long()).detach()
            with torch.no_grad(), autocast(enabled=use_amp):
                round_fwd_sv = model.fwd_interrogator(prev_hidden, round_pred_embeds)
                round_retro_sv = model.retro_interrogator(prev_retro_hidden, round_pred_embeds)
            del round_pred_embeds

            # Correction pass — full dual-context with agentic queries
            with autocast(enabled=use_amp):
                refined, round_intermediates = model.correction_pass(
                    prev_preds,                                      # predictions as input
                    round_fwd_sv, round_retro_sv,
                    prev_hidden, prev_retro_hidden,                  # final cross-attn (dual)
                    prev_intermediates, prev_retro_intermediates,     # interleaved cross-attn (dual)
                    iteration_idx=round_idx + 1,
                    query_context=prev_queries,
                    query_positions=prev_query_positions,
                )
                refined_normed = model.ln_f(refined).reshape(-1, refined.shape[-1])
                round_loss = chunked_cross_entropy(
                    refined_normed, output_weight, targets_flat,
                    z_loss_coeff=Z_LOSS_COEFF,
                    soft_alt_weights=corr_soft_alt_weights,
                    soft_alt_indices=corr_soft_alt_indices,
                )
                del refined_normed

            with torch.no_grad():
                rh = model.ln_f(refined.detach()).reshape(-1, refined.shape[-1])
                round_preds = chunked_predictions(rh, output_weight).reshape(B, T)
                del rh

            # Per-round error prediction training on refined hidden
            refined_det = refined.detach()
            with autocast(enabled=use_amp):
                round_err_logits = model.error_predictor(refined_det)
                round_err_target = (round_preds != targets).float().unsqueeze(-1)
                round_err_loss = F.binary_cross_entropy_with_logits(round_err_logits, round_err_target)

            if collect_metrics:
                round_bpt = round_loss.item() / LN2
                did_help = round_bpt < prev_bpt
                halt_prob = 0.0
                if halt_predictor:
                    feat = halt_predictor.compute_features(
                        round_idx, max_query_rounds,
                        round_bpt, std_fwd_bpt, prev_bpt, std_corr_bpt)
                    halt_prob = halt_predictor.predict_halt(feat)
                    halt_predictor.record_experience(feat, did_help)

                with torch.no_grad():
                    round_err_pred = (torch.sigmoid(round_err_logits) > 0.5).float()
                    round_err_acc = (round_err_pred == round_err_target).float().mean().item()
                    del round_err_pred

                oracle_error_rate = (prev_preds != targets).float().mean().item()
                iter_entry = {
                    'iteration': round_idx + 1,
                    'bpt': round_bpt,
                    'delta_from_fwd': std_fwd_bpt - round_bpt,
                    'delta_from_prev': prev_bpt - round_bpt,
                    'did_help': did_help, 'halt_prob': halt_prob,
                    'error_rate': oracle_error_rate,
                    'err_pred_acc': round_err_acc,
                }
                prev_bpt = round_bpt

            del round_err_logits, round_err_target

            if torch.isnan(round_loss) or torch.isinf(round_loss):
                print(f"  [WARNING] round_loss is NaN/Inf at round {round_idx}, skipping backward")
                del round_loss, round_err_loss, refined, refined_det
                del round_intermediates
                break
            # Backward — frees round's correction graph + prev_queries graph
            scaler.scale((round_loss + round_err_loss) / accumulate).backward()
            del round_loss, round_err_loss

            # Fresh retro on this round's predictions (no_grad — just for context)
            with torch.no_grad(), autocast(enabled=use_amp):
                round_retro_out = model.retro_pass(round_preds.long())
            round_retro_hidden = round_retro_out.hidden
            round_retro_intermediates = round_retro_out.intermediates
            del round_retro_out

            # Retro boost: train retro_update on positions flipped wrong→correct this round
            round_improved_mask = (round_preds == targets) & (prev_preds != targets)
            n_round_improved = round_improved_mask.sum().item()
            if n_round_improved > 0:
                with autocast(enabled=use_amp):
                    with torch.no_grad():
                        old_embed = model.token_embed(prev_preds.long()).detach()
                        new_embed = model.token_embed(round_preds.long()).detach()
                    boosted_retro = model.retro_update(
                        round_retro_hidden, old_embed, new_embed, round_improved_mask)
                    del old_embed, new_embed

                    round_correct_mask = (round_preds == targets).float()
                    boosted_normed = model.ln_f(boosted_retro).reshape(-1, boosted_retro.shape[-1])
                    correct_flat = round_correct_mask.reshape(-1)
                    del boosted_retro, round_correct_mask

                    boost_loss_sum = torch.tensor(0.0, device=boosted_normed.device, dtype=torch.float32)
                    boost_z_sum = torch.tensor(0.0, device=boosted_normed.device, dtype=torch.float32)
                    boost_chunk = 256
                    for cs in range(0, B * T, boost_chunk):
                        ce_end = min(cs + boost_chunk, B * T)
                        ch_logits = F.linear(boosted_normed[cs:ce_end], output_weight)
                        ch_ce = F.cross_entropy(ch_logits, inputs_flat[cs:ce_end], reduction='none')
                        boost_loss_sum = boost_loss_sum + (ch_ce * correct_flat[cs:ce_end]).sum()
                        ch_lse = torch.logsumexp(ch_logits, dim=-1)
                        boost_z_sum = boost_z_sum + Z_LOSS_COEFF * ch_lse.pow(2).sum()
                        del ch_logits, ch_ce, ch_lse
                    iter_boost_loss = boost_loss_sum / correct_flat.sum().clamp(min=1.0) + boost_z_sum / (B * T)
                    del boosted_normed, correct_flat, boost_loss_sum, boost_z_sum

                scaler.scale(iter_boost_loss / accumulate).backward()
                if collect_metrics:
                    iter_entry['retro_boost_loss'] = iter_boost_loss.item()
                    iter_entry['n_improved'] = n_round_improved
                del iter_boost_loss
            else:
                if collect_metrics:
                    iter_entry['n_improved'] = 0
            del round_improved_mask

            # Generate next-round queries (ON GRAPH — next backward trains agentic_query)
            # Use predicted error positions — matches inference (no oracle)
            with torch.no_grad(), autocast(enabled=use_amp):
                round_err_probs = torch.sigmoid(model.error_predictor(refined_det).squeeze(-1))
                round_predicted_error_mask = (round_err_probs > 0.5)
                del round_err_probs
            round_error_indices, round_query_valid = model.select_error_positions(round_predicted_error_mask, max_queries)
            del round_predicted_error_mask
            round_queries = model.agentic_query(
                refined_det, round_error_indices, round_query_valid,
                refined_det, round_retro_hidden)
            round_retro_queries = model.agentic_query(
                round_retro_hidden, round_error_indices, round_query_valid,
                refined_det, round_retro_hidden)

            # FREE previous round data
            del prev_intermediates, prev_retro_intermediates
            del prev_queries, prev_query_positions

            # Chain forward
            prev_hidden = refined_det
            prev_intermediates = round_intermediates
            prev_retro_hidden = round_retro_hidden
            prev_retro_intermediates = round_retro_intermediates
            prev_preds = round_preds
            prev_queries = torch.cat([round_queries, round_retro_queries], dim=1)
            prev_query_positions = torch.cat([round_error_indices, round_error_indices], dim=1)
            del refined, round_queries, round_retro_queries, round_error_indices, round_query_valid

            # MTP from refined hidden
            if active_horizon > 1:
                for mtp_h in range(2, active_horizon + 1):
                    shift = mtp_h - 1
                    if T > shift:
                        multi_heads.ensure_head(mtp_h, device=prev_hidden.device)
                        mtp_weight = multi_heads.heads[str(mtp_h)].weight
                        h_input = model.ln_f(prev_hidden[:, :-shift, :]).detach()
                        h_targets_flat = targets[:, shift:].reshape(-1)
                        with autocast(enabled=use_amp):
                            h_flat = h_input.reshape(-1, h_input.shape[-1])
                            h_loss = chunked_cross_entropy(h_flat, mtp_weight, h_targets_flat)
                            del h_flat
                        if collect_metrics:
                            iter_entry[f'h{mtp_h}_bpt'] = h_loss.item() / LN2
                            with torch.no_grad():
                                h_flat_m = h_input.reshape(-1, h_input.shape[-1])
                                h_preds = chunked_predictions(h_flat_m, mtp_weight)
                                iter_entry[f'h{mtp_h}_acc'] = (h_preds == h_targets_flat).float().mean().item()
                                del h_flat_m, h_preds
                        del h_input
                        scaler.scale(h_loss / accumulate).backward()
                        del h_loss

            if collect_metrics:
                iter_metrics_list.append(iter_entry)
            if (collect_metrics and halt_predictor and halt_prob > 0.8
                and len(halt_predictor.experience_buffer) >= halt_predictor.min_experience):
                halt_predictor.total_halts += 1
                break

        # Cleanup after refinement loop
        del prev_hidden, prev_preds, prev_retro_hidden
        del prev_intermediates, prev_retro_intermediates
        del prev_queries, prev_query_positions
        del corr_soft_alt_weights, corr_soft_alt_indices
    else:
        # No refinement — clean up here instead
        del fwd_state_vecs, retro_state_vecs
        if max_query_rounds == 0:
            del fwd_hidden, retro_hidden
    del corr_hidden_for_iter, corr_hidden_detached
    del corr_intermediates
    del corr_loss, err_pred_loss

    if not collect_metrics:
        return None

    # Detailed metrics
    with torch.no_grad():
        if compute_detailed_metrics:
            corr_correct_mask = (corrected_preds == targets)
            fwd_correct_float = fwd_correct_mask.float()
            corr_correct_float = corr_correct_mask.float()

            win_mask = corr_correct_float > fwd_correct_float
            harm_mask = fwd_correct_float > corr_correct_float
            hold_mask = ~win_mask & ~harm_mask

            metrics['win_rate'] = win_mask.float().mean().item()
            metrics['harm_rate'] = harm_mask.float().mean().item()
            metrics['fwd_error_rate'] = 1.0 - fwd_correct_float.mean().item()
            metrics['corr_error_rate'] = 1.0 - corr_correct_float.mean().item()

            prob_diff = corr_target_probs - fwd_target_probs
            metrics['prob_lift'] = prob_diff.mean().item()
            metrics['win_prob_lift'] = prob_diff[win_mask].mean().item() if win_mask.any() else 0.0
            metrics['harm_prob_lift'] = prob_diff[harm_mask].mean().item() if harm_mask.any() else 0.0
            metrics['hold_prob_lift'] = prob_diff[hold_mask].mean().item() if hold_mask.any() else 0.0

            del prob_diff, win_mask, harm_mask, hold_mask, corr_target_probs
        else:
            metrics['win_rate'] = 0.0
            metrics['harm_rate'] = 0.0
            metrics['fwd_error_rate'] = 0.0
            metrics['corr_error_rate'] = 0.0
            metrics['prob_lift'] = 0.0
            metrics['win_prob_lift'] = 0.0
            metrics['harm_prob_lift'] = 0.0
            metrics['hold_prob_lift'] = 0.0

        del fwd_target_probs

    fwd_bpt = metrics['fwd_loss'] / LN2
    retro_bpc = metrics['retro_loss'] / LN2
    corr_bpt = metrics['corr_loss'] / LN2
    retro_coverage = retro_n_correct.item() / (B * T)
    retro_boost_bpt = metrics['retro_boost_loss'] / LN2 if 'retro_boost_loss' in metrics else 0.0
    n_corr_improved = metrics.get('n_corr_improved', 0)
    vram_mb = torch.cuda.memory_allocated() / 1024 / 1024

    return {
        'fwd_bpt': fwd_bpt,
        'retro_bpc': retro_bpc,
        'retro_coverage': retro_coverage,
        'retro_boost_bpt': retro_boost_bpt,
        'n_corr_improved': n_corr_improved,
        'corr_bpt': corr_bpt,
        'delta': fwd_bpt - corr_bpt,
        'win_rate': metrics['win_rate'],
        'harm_rate': metrics['harm_rate'],
        'h1_win': metrics['win_rate'],
        'fwd_error_rate': metrics['fwd_error_rate'],
        'corr_error_rate': metrics['corr_error_rate'],
        'prob_lift': metrics['prob_lift'],
        'win_prob_lift': metrics['win_prob_lift'],
        'harm_prob_lift': metrics['harm_prob_lift'],
        'hold_prob_lift': metrics['hold_prob_lift'],
        'gate_acc': metrics.get('gate_acc', 0.0),
        'active_horizon': active_horizon,
        'vram_mb': vram_mb,
        'iter_metrics_list': iter_metrics_list,
        **{k: v for k, v in metrics.items() if k.startswith('h') and k[1].isdigit()},
    }


# ============================================================================
# Main Training Loop
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train Reentrant Transformer on The Pile",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Presets:
  --standard    Recommended config for RTX 5090 32GB fresh training:
                batch_size=7, accumulate=140 (1M tok/step), compile,
                weight-split, max-query-rounds=3, lr=1e-4, warmup=2000, total-steps=100000

Example:
  python -m reentrant_transformers.train_pile --standard
  python -m reentrant_transformers.train_pile --standard --checkpoint reentrant_step_1000.pt
""")

    # Preset
    parser.add_argument("--standard", action="store_true",
                        help="Recommended defaults: batch=7, accum=140 (1M tok/step), compile, weight-split, 3 query rounds")

    # Core training
    parser.add_argument("--checkpoint", type=str, help="Checkpoint to resume from")
    parser.add_argument("--batch_size", type=int, default=None, help="Micro-batch size (default: 4)")
    parser.add_argument("--accumulate", type=int, default=None, help="Gradient accumulation steps (default: 32, standard: 256)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate")
    parser.add_argument("--epochs", type=int, default=1, help="Epochs")

    # Data
    parser.add_argument("--pile-dirs", nargs="+", default=["D:/pile", "F:/pile"])
    parser.add_argument("--prefetch", type=int, default=32, help="Prefetch batches")

    # Logging & checkpoints
    parser.add_argument("--log-interval", type=int, default=10, help="Log every N steps")
    parser.add_argument("--save-interval", type=int, default=1000, help="Save every N steps")
    parser.add_argument("--no-monitor", action="store_true", help="Disable GUI monitor")
    parser.add_argument("--debug-memory", action="store_true", help="Print VRAM usage each step")

    # LR schedule
    parser.add_argument("--warmup-steps", type=int, default=2000, help="LR warmup steps")
    parser.add_argument("--total-steps", type=int, default=100000, help="Total training steps for LR schedule")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="Minimum LR as fraction of peak (cosine decay target)")

    # Architecture
    parser.add_argument("--cross-attn-interval", type=int, default=2, help="Interleaved cross-attn interval (0=off, 2=every other block)")
    parser.add_argument("--max-correction-iterations", type=int, default=0,
                        help="Legacy flag — mapped to --max-query-rounds")
    parser.add_argument("--max-query-rounds", type=int, default=None,
                        help="Max agentic refinement rounds (0=off, 1-3 rounds of targeted queries)")
    parser.add_argument("--parallel-blocks", action="store_true", help="Use parallel block mode (PaLM-style)")

    # Optimizations
    parser.add_argument("--compile", action="store_true", help="Use torch.compile on blocks")
    parser.add_argument("--sac", action="store_true",
                        help="Selective activation checkpointing (saves matmuls, ~90%% faster backward)")
    parser.add_argument("--weight-split", action="store_true",
                        help="BF16+INT8 weight splitting (saves ~1.5GB VRAM)")
    parser.add_argument("--no-8bit", action="store_true", help="Force regular AdamW (not recommended)")

    args = parser.parse_args()

    # ===== Apply --standard preset (explicit flags override) =====
    if args.standard:
        if args.batch_size is None:
            args.batch_size = 7
        if args.accumulate is None:
            args.accumulate = 140  # 7 * 140 * 1024 ≈ 1M tokens/step
        if args.max_query_rounds is None and args.max_correction_iterations == 0:
            args.max_query_rounds = 3
        args.compile = True
        args.weight_split = True

    # Apply defaults for non-standard mode
    if args.batch_size is None:
        args.batch_size = 4
    if args.accumulate is None:
        args.accumulate = 32

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ===== Load or create model =====
    scaler_state = None

    if args.checkpoint:
        print(f"Loading checkpoint: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, weights_only=False, map_location='cpu')
        config = ckpt['config']
        config.device = device
        if args.parallel_blocks:
            config.parallel_blocks = True
        if not hasattr(config, 'cross_attn_interval'):
            config.cross_attn_interval = 0
        config.cross_attn_interval = args.cross_attn_interval
        # Agentic attention: map legacy flag or use new arg
        if args.max_query_rounds is not None:
            config.max_query_rounds = args.max_query_rounds
        elif args.max_correction_iterations > 0:
            config.max_query_rounds = args.max_correction_iterations
        if not hasattr(config, 'max_query_rounds'):
            config.max_query_rounds = 0
        if not hasattr(config, 'max_queries_per_round'):
            config.max_queries_per_round = 128

        model = ReentrantTransformer(config)
        state_dict = ckpt['model_state_dict']
        if any('_orig_mod.' in k for k in state_dict.keys()):
            state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
        # Handle iteration_embed shape mismatch (old=7, new=max_query_rounds+1)
        ckpt_iter_key = 'iteration_embed.weight'
        if ckpt_iter_key in state_dict:
            ckpt_shape = state_dict[ckpt_iter_key].shape[0]
            model_shape = model.iteration_embed.weight.shape[0]
            if ckpt_shape != model_shape:
                n_copy = min(ckpt_shape, model_shape)
                model.iteration_embed.weight.data[:n_copy] = state_dict[ckpt_iter_key][:n_copy]
                del state_dict[ckpt_iter_key]
                print(f"  Migrated iteration_embed: {ckpt_shape} -> {model_shape} (copied {n_copy})")
        # Migrate error_gate → error_predictor (architecture expanded, skip old weights)
        old_gate_keys = [k for k in state_dict if k.startswith('error_gate.')]
        if old_gate_keys:
            for k in old_gate_keys:
                del state_dict[k]
            print(f"  Migrated error_gate -> error_predictor (fresh init, expanded architecture)")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"  New modules (fresh init): {[k.split('.')[0] for k in missing[:5]]}")
        if unexpected:
            print(f"  Skipped old modules: {[k.split('.')[0] for k in unexpected[:5]]}")

        # Migrate state queries/seeds → SelfInterrogator selectors
        for old_key, new_attr in [
            ('fwd_state_queries', 'fwd_interrogator'),
            ('retro_state_queries', 'retro_interrogator'),
            ('fwd_query_gen.base_queries', 'fwd_interrogator'),
            ('retro_query_gen.base_queries', 'retro_interrogator'),
            ('fwd_state_extractor.seeds', 'fwd_interrogator'),
            ('retro_state_extractor.seeds', 'retro_interrogator'),
        ]:
            if old_key in state_dict:
                getattr(model, new_attr).selectors.data.copy_(state_dict[old_key])
                print(f"  Migrated {old_key} -> {new_attr}.selectors")

        del state_dict
        print(f"  Loaded from step {ckpt.get('global_step', '?')}")

        multi_heads = MultiTokenHeads(
            config.embed_dim, config.vocab_size, device='cpu',
            output_weight=model.output.weight.data,
        )
        if 'multi_heads_state_dict' in ckpt:
            # Load existing heads first, then extend to max
            saved_h = ckpt.get('active_horizon', 1)
            multi_heads.set_horizon(saved_h)
            try:
                multi_heads.load_state_dict(ckpt['multi_heads_state_dict'])
                print(f"  Loaded multi-token heads (horizon +{saved_h})")
            except Exception:
                print(f"  Multi-token heads incompatible, starting fresh")
        # Force all horizons active
        multi_heads.set_horizon(4)
        print(f"  Active horizon: +{multi_heads.active_horizon}")

        start_step = ckpt.get('global_step', 0)
        # Only discard optimizer state if structural changes affect block weights.
        # Removed/added leaf modules (like pred_retro_history → agentic_query)
        # don't corrupt existing param optimizer state — 8-bit loader handles matching.
        # Always preserve scaler state to avoid gradient scale reset.
        optimizer_state = ckpt.get('optimizer_state_dict', None)
        scaler_state = ckpt.get('scaler_state_dict', None)
        if unexpected:
            # 8-bit optimizer loader matches by param name, so regular state_dict
            # can safely be skipped (it's the pre-8bit legacy path anyway)
            optimizer_state = None
        mtp_optimizer_state = ckpt.get('mtp_optimizer_state', None)
        ckpt_8bit_state = ckpt.get('optimizer_8bit_state', None)
        total_training_time = ckpt.get('total_training_time', 0.0)
        ckpt_halt_predictor = {
            'state_dict': ckpt.get('halt_predictor_state_dict'),
            'buffer': ckpt.get('halt_predictor_buffer'),
            'halts': ckpt.get('halt_predictor_halts', 0),
        } if 'halt_predictor_state_dict' in ckpt else None
        del ckpt
        gc.collect()

    else:
        print("Creating new Reentrant Transformer")
        max_qr = args.max_query_rounds if args.max_query_rounds is not None else (
            args.max_correction_iterations if args.max_correction_iterations > 0 else 3)
        config = ReentrantConfig(
            vocab_size=VOCAB_SIZE + 21,  # tiktoken + special tokens
            device=device,
            parallel_blocks=args.parallel_blocks,
            cross_attn_interval=args.cross_attn_interval,
            max_query_rounds=max_qr,
        )
        model = ReentrantTransformer(config)
        multi_heads = MultiTokenHeads(
            config.embed_dim, config.vocab_size, device='cpu',
            output_weight=model.output.weight.data,
        )
        start_step = 0
        optimizer_state = None
        mtp_optimizer_state = None
        ckpt_8bit_state = None
        total_training_time = 0.0
        ckpt_halt_predictor = None

    model = model.to(device)
    multi_heads = multi_heads.to(device)

    # Agentic refinement — halt predictor disabled (let all rounds run)
    halt_predictor = None
    if config.max_query_rounds > 0:
        print(f"Agentic refinement: up to {config.max_query_rounds} query rounds ({config.max_queries_per_round} max queries/round)")

    if args.compile:
        print("Compiling model blocks with torch.compile...")
        n_blocks = len(model.blocks)
        for i in range(n_blocks):
            model.blocks[i] = torch.compile(model.blocks[i], mode="default", dynamic=True)
        print(f"  Compiled {n_blocks} blocks")
        # Compile cross-attention modules (called outside checkpoint for flex_attention)
        if model.shared_cross_attn is not None:
            model.shared_cross_attn = torch.compile(model.shared_cross_attn, mode="default", dynamic=True)
            print(f"  Compiled shared cross-attn ({len(model.cross_attn_block_indices)} interleaved calls)")
        model.corr_cross_attn = torch.compile(model.corr_cross_attn, mode="default", dynamic=True)
        print(f"  Compiled final cross-attn")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params/1e9:.2f}B parameters")

    # ===== Optimizer =====
    # Separate param groups: embeddings + norms get no weight decay (OLMo 3)
    no_decay_names = {'token_embed', 'state_pos_embed', 'retro_state_pos_embed', 'direction_embed'}
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # No weight decay for: embeddings, norm weights, any bias, state queries
        is_embedding = any(nd in name for nd in no_decay_names)
        is_norm_weight = 'norm' in name and name.endswith('.weight')
        is_bias = name.endswith('.bias')
        is_state_query = 'base_queries' in name
        if is_embedding or is_norm_weight or is_bias or is_state_query:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    n_decay = sum(p.numel() for p in decay_params)
    n_no_decay = sum(p.numel() for p in no_decay_params)
    print(f"Optimizer param groups: {n_decay/1e6:.1f}M decay, {n_no_decay/1e6:.1f}M no-decay")

    opt_kwargs = dict(lr=args.lr, betas=(0.9, 0.95))
    param_groups = [
        {'params': decay_params, 'weight_decay': 0.1},
        {'params': no_decay_params, 'weight_decay': 0.0},
    ]

    if HAS_BNB and not args.no_8bit:
        print("Using 8-bit AdamW optimizer (saves ~14GB VRAM)")
        optimizer = bnb.optim.AdamW8bit(param_groups, **opt_kwargs)
    else:
        if not HAS_BNB:
            print("WARNING: bitsandbytes not installed. Regular AdamW uses ~18GB for optimizer states.")
        optimizer = torch.optim.AdamW(param_groups, **opt_kwargs)

    # Load 8-bit optimizer state (preserved uint8 format, no de-quantization)
    if optimizer_state is not None:
        # Legacy state_dict format — skip (de-quantizes to fp32, wastes ~5GB VRAM)
        print(f"  Skipping legacy optimizer state (fp32 format)")
        del optimizer_state
        gc.collect()
    # Add MTP heads as separate param group (with weight decay)
    mtp_opt_kwargs = dict(lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    mtp_params = list(multi_heads.parameters())
    if mtp_params:
        optimizer.add_param_group({'params': mtp_params, **mtp_opt_kwargs})

    # Legacy MTP optimizer state — skip
    if mtp_optimizer_state is not None:
        del mtp_optimizer_state

    # Load 8-bit optimizer state (model + MTP, native uint8)
    if ckpt_8bit_state is not None:
        n_loaded = _load_8bit_optimizer_state(optimizer, model, multi_heads, ckpt_8bit_state)
        print(f"  Loaded 8-bit optimizer state ({n_loaded} params, native uint8)")
        del ckpt_8bit_state

    scaler = GradScaler('cuda')
    if scaler_state is not None:
        try:
            scaler.load_state_dict(scaler_state)
            print("  Loaded GradScaler state")
        except Exception as e:
            print(f"  Couldn't load scaler state: {e}")
        del scaler_state

    # ===== Weight splitting (BF16 + INT8 ULP correction) =====
    # Must be BEFORE compile warmup so compiled graphs trace with BF16 params.
    # FP32 is only used temporarily during optimizer.step() (not inside compiled blocks).
    weight_split = None
    if args.weight_split:
        weight_split = WeightSplitManager()
        n_split, saved = weight_split.split_weights(('', model), ('mtp.', multi_heads))
        print(f"Weight splitting enabled: {n_split} params, saved ~{saved / 1e6:.0f}MB")
        print(f"  VRAM after split: {torch.cuda.memory_allocated() / 1e6:.0f}MB")

    # ===== Selective Activation Checkpointing (SAC) =====
    if args.sac:
        from reentrant_transformers.model import HAS_SAC
        if not HAS_SAC:
            print("WARNING: SAC requires PyTorch 2.4+. Falling back to full checkpointing.")
        else:
            model.selective_checkpointing = True
            print("Selective activation checkpointing enabled (saves mm outputs, recomputes rest)")
            if args.compile:
                print("  NOTE: SAC has reduced benefit with --compile (compiled blocks are opaque to SAC policy)")

    # ===== Compile warmup (after optimizer is ready) =====
    if args.compile:
        # Warm-up in training mode — gradient checkpointing active.
        # eval() mode skips checkpoint() calls, so torch.compile would never see
        # that code path and would recompile on the first real training step.
        print("  Warming up compiled blocks (3 passes x dummy batch)...", flush=True)
        warmup_B = 1  # Minimal batch for warmup (saves VRAM)
        warmup_T = config.seq_length
        warmup_tokens = torch.randint(0, config.vocab_size, (warmup_B, warmup_T), device=device)
        warmup_weight = model.output.weight
        model.train()
        with autocast(enabled=True):
            # Pass 1: forward + retro + correction (no prev_predictions)
            fwd_out = model.forward_pass(warmup_tokens)
            fwd_out.hidden.sum().backward()  # compile block backward (same path as training)
            retro_out = model.retro_pass(warmup_tokens)
            retro_out.hidden_graph.sum().backward()  # hidden_graph is on-graph x
            # Self-interrogation warmup
            warmup_pred_embeds = model.token_embed(warmup_tokens).detach()
            warmup_fwd_sv = model.fwd_interrogator(fwd_out.hidden.detach(), warmup_pred_embeds)
            warmup_retro_sv = model.retro_interrogator(retro_out.hidden, warmup_pred_embeds)
            corr_hidden, _ = model.correction_pass(
                warmup_tokens, warmup_fwd_sv, warmup_retro_sv,
                fwd_out.hidden.detach(), retro_out.hidden,
                fwd_out.intermediates, retro_out.intermediates,
            )
            del warmup_pred_embeds, warmup_fwd_sv, warmup_retro_sv
            # Warm up chunked CE path — use matching sizes
            warmup_targets = warmup_tokens[:, 1:].reshape(-1)  # [B*(T-1)]
            corr_h_flat = model.ln_f(corr_hidden[:, :-1, :]).reshape(-1, corr_hidden.shape[-1])
            chunked_cross_entropy(corr_h_flat, warmup_weight, warmup_targets).backward()
            del corr_hidden, corr_h_flat, fwd_out, retro_out, warmup_targets
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            # Pass 2: agentic queries + dual-context refinement path
            if config.max_query_rounds > 0:
                fwd_out2 = model.forward_pass(warmup_tokens)
                fwd_out2.hidden.sum().backward()
                retro_out2 = model.retro_pass(warmup_tokens)
                retro_out2.hidden_graph.sum().backward()

                # Warmup: agentic queries (exercise AgenticQueryHead)
                warmup_err = torch.ones(1, warmup_T, device=device, dtype=torch.bool)
                w_idx, w_valid = model.select_error_positions(warmup_err, 64)
                w_fwd_q = model.agentic_query(
                    fwd_out2.hidden.detach(), w_idx, w_valid,
                    fwd_out2.hidden.detach(), fwd_out2.hidden.detach())
                w_retro_q = model.agentic_query(
                    retro_out2.hidden, w_idx, w_valid,
                    fwd_out2.hidden.detach(), retro_out2.hidden)
                w_qc = torch.cat([w_fwd_q, w_retro_q], dim=1)
                w_qp = torch.cat([w_idx, w_idx], dim=1)

                # State vecs + correction with queries + intermediate capture
                warmup_pe2 = model.token_embed(warmup_tokens).detach()
                warmup_fsv2 = model.fwd_interrogator(fwd_out2.hidden.detach(), warmup_pe2)
                warmup_rsv2 = model.retro_interrogator(retro_out2.hidden, warmup_pe2)
                corr_h2, corr_int2 = model.correction_pass(
                    warmup_tokens, warmup_fsv2, warmup_rsv2,
                    fwd_out2.hidden.detach(), retro_out2.hidden,
                    fwd_out2.intermediates, retro_out2.intermediates,
                    query_context=w_qc, query_positions=w_qp,
                )

                # Get predictions, fresh retro (exercises no_grad retro path)
                with torch.no_grad(), autocast():
                    w_preds = chunked_predictions(
                        model.ln_f(corr_h2).reshape(-1, corr_h2.shape[-1]), warmup_weight
                    ).reshape(1, -1)
                    w_retro2 = model.retro_pass(w_preds.long())

                # Correction queries for refinement round
                w_corr_q = model.agentic_query(
                    corr_h2.detach(), w_idx, w_valid,
                    corr_h2.detach(), w_retro2.hidden)
                w_corr_rq = model.agentic_query(
                    w_retro2.hidden, w_idx, w_valid,
                    corr_h2.detach(), w_retro2.hidden)
                w_corr_qc = torch.cat([w_corr_q, w_corr_rq], dim=1)

                # Refinement: dual-context with fresh retro intermediates
                w_pe2r = model.token_embed(w_preds.long()).detach()
                with torch.no_grad(), autocast():
                    w_fsv2r = model.fwd_interrogator(corr_h2.detach(), w_pe2r)
                    w_rsv2r = model.retro_interrogator(w_retro2.hidden, w_pe2r)
                refined2, _ = model.correction_pass(
                    w_preds,
                    w_fsv2r, w_rsv2r,
                    corr_h2.detach(), w_retro2.hidden,
                    corr_int2, w_retro2.intermediates,     # dual-context
                    iteration_idx=1,
                    query_context=w_corr_qc, query_positions=w_qp,
                )

                # Backward + cleanup
                warmup_targets2 = warmup_tokens[:, 1:].reshape(-1)
                ref_h_flat = model.ln_f(refined2[:, :-1, :]).reshape(-1, refined2.shape[-1])
                chunked_cross_entropy(ref_h_flat, warmup_weight, warmup_targets2).backward()
                del (corr_h2, corr_int2, refined2, ref_h_flat, fwd_out2, retro_out2,
                     warmup_targets2, w_retro2, warmup_pe2, w_pe2r, warmup_fsv2, warmup_rsv2,
                     w_fsv2r, w_rsv2r, w_fwd_q, w_retro_q, w_corr_q, w_corr_rq,
                     w_qc, w_qp, w_corr_qc, w_preds, warmup_err, w_idx, w_valid)
        del warmup_tokens, warmup_weight
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print(f"  Warm-up complete. VRAM: {torch.cuda.memory_allocated() / 1e6:.0f}MB", flush=True)

    # ===== Data loader =====
    print(f"\nInitializing Pile loader...")
    loader = PrefetchingPileLoader(
        pile_dirs=args.pile_dirs,
        seq_length=config.seq_length,
        batch_size=args.batch_size,
        prefetch_batches=args.prefetch,
        device=device,
    )
    loader.start()

    print("Waiting for prefetch buffer to fill...")
    while loader.qsize() < min(50, args.prefetch):
        time.sleep(0.5)
    print(f"  Buffer ready: {loader.qsize()} batches")

    # ===== Monitor =====
    monitor = None
    log_file = "training_reentrant_log.json"
    if not args.no_monitor:
        try:
            from reentrant_transformers.monitor import TrainingMonitor, MonitorGUI
            monitor = TrainingMonitor(log_path=log_file)
            print(f"Monitor logging to: {log_file}")
            def run_monitor_gui():
                try:
                    MonitorGUI(log_path=log_file).run()
                except Exception as e:
                    print(f"Monitor GUI crashed: {e}")
            threading.Thread(target=run_monitor_gui, daemon=True).start()
        except ImportError:
            print("Monitor not available (monitor.py not found)")
        except Exception as e:
            print(f"Monitor failed: {e}")

    # ===== Training loop =====
    tokens_per_step = args.batch_size * args.accumulate * config.seq_length

    def format_time(seconds):
        hours, remainder = divmod(int(seconds), 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours}:{minutes:02d}:{secs:02d}"

    total_tokens = start_step * tokens_per_step

    tok_per_step = args.batch_size * args.accumulate * config.seq_length
    print(f"\n{'='*60}")
    print(f"Reentrant Transformer Training on The Pile")
    if args.standard:
        print(f"  Preset: --standard")
    print(f"  Batch size: {args.batch_size} x {args.accumulate} = {args.batch_size * args.accumulate} ({tok_per_step/1e6:.1f}M tok/step)")
    print(f"  Learning rate: {args.lr}")
    print(f"  Block mode: {'parallel' if config.parallel_blocks else 'sequential'}")
    print(f"  LR schedule: warmup {args.warmup_steps} steps, cosine decay to {args.min_lr_ratio*100:.0f}% over {args.total_steps} steps")
    print(f"  Starting from step: {start_step}")
    print(f"  Total tokens processed: {total_tokens/1e9:.2f}B")
    print(f"  Total training time: {format_time(total_training_time)}")
    if weight_split:
        print(f"  Weight splitting: BF16+INT8 (saves ~{sum(c.numel() for c in weight_split.corrections.values()) / 1e6:.0f}MB)")
    if model.selective_checkpointing:
        print(f"  SAC: saving mm outputs (~90% less recomputation)")
    print(f"{'='*60}\n")

    global_step = start_step
    epoch = 0
    running_metrics = {}
    start_time = time.time()

    best_fwd_bpt = float('inf')
    best_corr_bpt = float('inf')
    best_delta = 0.0

    # MTP config
    MTP_BASE_THRESHOLD = 4.0
    MTP_THRESHOLD_DELTA = 0.5
    MTP_COOLDOWN = 500
    MTP_MAX_HORIZON = 4
    last_horizon_step = 0

    def get_horizon_threshold(h):
        return MTP_BASE_THRESHOLD + (h - 1) * MTP_THRESHOLD_DELTA

    # SkipStepAdamW: skip optimizer step when grad_norm spikes (OLMo 3)
    SKIP_STEP_WINDOW = 128
    SKIP_STEP_SIGMA = 6.0
    grad_norm_history = collections.deque(maxlen=SKIP_STEP_WINDOW)
    n_skipped_steps = 0

    # LR schedule: linear warmup then cosine decay to min_lr_ratio of peak (OLMo 3)
    peak_lr = args.lr
    min_lr = peak_lr * args.min_lr_ratio

    def get_lr(step):
        if step < args.warmup_steps:
            # Linear warmup
            return peak_lr * (step / max(1, args.warmup_steps))
        # Cosine decay
        progress = (step - args.warmup_steps) / max(1, args.total_steps - args.warmup_steps)
        progress = min(progress, 1.0)
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    # Set initial LR based on start_step (handles resume correctly)
    current_lr = get_lr(start_step)
    for pg in optimizer.param_groups:
        pg['lr'] = current_lr
    print(f"  Initial LR: {current_lr:.2e} (step {start_step})")

    gc.disable()

    try:
        for epoch in range(args.epochs):
            print(f"\n=== Epoch {epoch + 1}/{args.epochs} ===")
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            batch_num = 0

            for batch in loader:
                batch_num += 1
                if batch_num <= 3:
                    print(f"  [DEBUG] Processing batch {batch_num}, shape={batch.shape}", flush=True)

                is_last_accum_batch = (accum_count == args.accumulate - 1)
                next_step_logs = ((global_step + 1) % args.log_interval == 0)
                need_detailed = is_last_accum_batch and next_step_logs
                need_metrics = is_last_accum_batch

                metrics = compute_loss(
                    model=model,
                    batch=batch,
                    device=device,
                    scaler=scaler,
                    optimizer=optimizer,
                    accumulate=args.accumulate,
                    use_amp=True,
                    multi_heads=multi_heads,
                    compute_detailed_metrics=need_detailed,
                    collect_metrics=need_metrics,
                    halt_predictor=halt_predictor,
                )

                if args.debug_memory and batch_num % args.accumulate == 0:
                    alloc = torch.cuda.memory_allocated() / 1e9
                    reserved = torch.cuda.memory_reserved() / 1e9
                    print(f"  [MEM] alloc={alloc:.2f}GB, reserved={reserved:.2f}GB", flush=True)

                if metrics is not None:
                    # Handle iter_metrics_list separately (list-of-dicts, not scalar)
                    if 'iter_metrics_list' in metrics and metrics['iter_metrics_list']:
                        running_metrics.setdefault('_iter_lists', []).append(metrics.pop('iter_metrics_list'))
                    else:
                        metrics.pop('iter_metrics_list', None)

                    detailed_keys = {
                        'win_rate', 'harm_rate', 'fwd_error_rate', 'corr_error_rate',
                        'prob_lift', 'h1_win', 'win_prob_lift', 'harm_prob_lift', 'hold_prob_lift',
                    }
                    for k, v in metrics.items():
                        if k not in running_metrics:
                            running_metrics[k] = []
                        if k in detailed_keys and not need_detailed:
                            continue
                        running_metrics[k].append(v)

                accum_count += 1

                if accum_count >= args.accumulate:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
                    if multi_heads.active_horizon > 1:
                        torch.nn.utils.clip_grad_norm_(multi_heads.parameters(), 1.0)

                    # SkipStepAdamW: skip when grad_norm spikes above 6σ
                    skip_this_step = False
                    if len(grad_norm_history) >= SKIP_STEP_WINDOW:
                        gn_mean = sum(grad_norm_history) / len(grad_norm_history)
                        gn_var = sum((x - gn_mean) ** 2 for x in grad_norm_history) / len(grad_norm_history)
                        gn_std = gn_var ** 0.5
                        if grad_norm > gn_mean + SKIP_STEP_SIGMA * gn_std:
                            skip_this_step = True
                            n_skipped_steps += 1
                            print(f"  [SKIP] grad_norm={grad_norm:.4f} > threshold={gn_mean + SKIP_STEP_SIGMA * gn_std:.4f} (mean={gn_mean:.4f}, std={gn_std:.4f}) — skipped {n_skipped_steps} total")
                    grad_norm_history.append(grad_norm)

                    if skip_this_step:
                        optimizer.zero_grad(set_to_none=True)
                        scaler.update()
                    else:
                        if weight_split:
                            weight_split.reconstruct_for_step()
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        if weight_split:
                            weight_split.split_after_step()

                    # Train halt predictor (own optimizer, independent of main model)
                    if halt_predictor is not None:
                        halt_predictor.train_step()

                    accum_count = 0
                    global_step += 1

                    # Update LR schedule
                    current_lr = get_lr(global_step)
                    for pg in optimizer.param_groups:
                        pg['lr'] = current_lr

                    if global_step % args.log_interval == 0:
                        # Pop iter_lists before scalar averaging
                        iter_lists = running_metrics.pop('_iter_lists', [])
                        avg = {k: sum(v)/len(v) for k, v in running_metrics.items()}

                        # Compute per-iteration averages across micro-batches
                        avg_iter_metrics = []
                        if iter_lists:
                            max_iters = max(len(il) for il in iter_lists)
                            for i in range(max_iters):
                                entries = [il[i] for il in iter_lists if i < len(il)]
                                if entries:
                                    entry = {
                                        'iteration': i + 1,
                                        'bpt': sum(e['bpt'] for e in entries) / len(entries),
                                        'delta_from_fwd': sum(e['delta_from_fwd'] for e in entries) / len(entries),
                                        'delta_from_prev': sum(e['delta_from_prev'] for e in entries) / len(entries),
                                        'did_help': sum(1 for e in entries if e['did_help']) / len(entries),
                                        'halt_prob': sum(e['halt_prob'] for e in entries) / len(entries),
                                        'n_queried': sum(e.get('n_queried', 0) for e in entries) / len(entries),
                                        'error_rate': sum(e.get('error_rate', 0) for e in entries) / len(entries),
                                        'err_pred_acc': sum(e.get('err_pred_acc', 0) for e in entries) / len(entries),
                                    }
                                    # Average MTP metrics per iteration
                                    for h in range(2, (multi_heads.active_horizon if multi_heads else 1) + 1):
                                        bpt_key = f'h{h}_bpt'
                                        acc_key = f'h{h}_acc'
                                        h_entries = [e for e in entries if bpt_key in e]
                                        if h_entries:
                                            entry[bpt_key] = sum(e[bpt_key] for e in h_entries) / len(h_entries)
                                            entry[acc_key] = sum(e[acc_key] for e in h_entries) / len(h_entries)
                                    avg_iter_metrics.append(entry)

                        session_elapsed = time.time() - start_time
                        current_total_time = total_training_time + session_elapsed
                        session_str = format_time(session_elapsed)
                        total_str = format_time(current_total_time)
                        elapsed_str = f"{session_str} (total: {total_str})"
                        total_tokens = global_step * tokens_per_step

                        fwd_bpt = avg['fwd_bpt']
                        corr_bpt = avg['corr_bpt']
                        win_rate = avg.get('h1_win', avg['win_rate'])
                        harm_rate = avg.get('harm_rate', 0.0)
                        delta_val = avg['delta']

                        if fwd_bpt < best_fwd_bpt:
                            best_fwd_bpt = fwd_bpt
                        if corr_bpt < best_corr_bpt:
                            best_corr_bpt = corr_bpt
                        if delta_val > best_delta:
                            best_delta = delta_val

                        # Auto-increase MTP horizon
                        current_h = multi_heads.active_horizon
                        steps_since_horizon = global_step - last_horizon_step
                        if current_h == 1:
                            current_h_corr_bpt = corr_bpt
                        else:
                            current_h_corr_bpt = avg.get(f'h{current_h}_corr_loss', float('inf')) / LN2
                        h_threshold = get_horizon_threshold(current_h)
                        if (current_h_corr_bpt < h_threshold and
                            steps_since_horizon >= MTP_COOLDOWN and
                            current_h < MTP_MAX_HORIZON):
                            old_mtp_params = set(multi_heads.parameters())
                            multi_heads.set_horizon(current_h + 1)
                            new_mtp_params = [p for p in multi_heads.parameters() if p not in old_mtp_params]
                            if new_mtp_params:
                                # MTP param group is the last one (after decay + no-decay model groups)
                                mtp_group_idx = len(optimizer.param_groups) - 1
                                if mtp_group_idx >= 2:  # decay, no-decay, mtp
                                    optimizer.param_groups[mtp_group_idx]['params'].extend(new_mtp_params)
                                else:
                                    optimizer.add_param_group({'params': new_mtp_params, **mtp_opt_kwargs})
                            last_horizon_step = global_step
                            print(f"\n  >>> HORIZON INCREASED: +{current_h} -> +{multi_heads.active_horizon}")

                        ppl_now = 2 ** fwd_bpt

                        h = multi_heads.active_horizon
                        vram_mb = avg.get('vram_mb', 0)

                        # Terminal output
                        print(f"\n  Step {global_step} | Epoch {epoch+1} | {elapsed_str} | Horizon +{h} | lr={current_lr:.2e} | buf={loader.qsize()} | VRAM={vram_mb:.0f}MB")
                        peak_corr = monitor.state.peak_corr_bpt if monitor else 0.0
                        print(f"    BPT: fwd={fwd_bpt:.3f} cor={corr_bpt:.3f} d={delta_val:+.3f} | best_cor={best_corr_bpt:.3f} peak_cor={peak_corr:.3f}")
                        gate_acc = avg.get('gate_acc', 0.0)

                        win_plift = avg.get('win_prob_lift', 0.0)
                        harm_plift = avg.get('harm_prob_lift', 0.0)
                        hold_plift = avg.get('hold_prob_lift', 0.0)
                        print(f"    Correction: win={win_rate*100:.1f}% harm={harm_rate*100:.1f}% | best_d={best_delta:.3f}")
                        print(f"    Prob lift: win={win_plift:+.4f} harm={harm_plift:+.4f} hold={hold_plift:+.4f}")
                        print(f"    Gate: err_pred_acc={gate_acc*100:.1f}%")
                        retro_boost_str = ""
                        if avg.get('retro_boost_bpt', 0) > 0:
                            retro_boost_str = f" | boost_bpt={avg['retro_boost_bpt']:.3f} n_improved={avg.get('n_corr_improved', 0):.0f}"
                        print(f"    Retro: coverage={avg['retro_coverage']*100:.1f}%{retro_boost_str}")

                        # Self-interrogator diagnostics
                        with torch.no_grad():
                            for qname, intr in [('fwd', model.fwd_interrogator), ('retro', model.retro_interrogator)]:
                                sel = intr.selectors
                                s_norm = F.normalize(sel, dim=-1)
                                sim = s_norm @ s_norm.T
                                mask = ~torch.eye(config.n_state_vecs, dtype=torch.bool, device=sim.device)
                                mean_sim = sim[mask].mean().item()
                                max_sim = sim[mask].max().item()
                                s1_norm = intr.s1_o_proj.weight.norm().item()
                                s2_norm = intr.s2_o_proj.weight.norm().item()
                                print(f"    {qname}_interr: sel_cos={mean_sim:.3f}/{max_sim:.3f} s1={s1_norm:.4f} s2={s2_norm:.4f}")

                        skip_str = f" | skipped={n_skipped_steps}" if n_skipped_steps > 0 else ""
                        print(f"    PPL: {ppl_now:.0f}{skip_str}")

                        fwd_acc_1 = 1.0 - avg.get('fwd_error_rate', 0)
                        corr_acc_1 = 1.0 - avg.get('corr_error_rate', 0)
                        acc_d_1 = corr_acc_1 - fwd_acc_1
                        print(f"    MTP +1: BPT fwd={fwd_bpt:.2f} cor={corr_bpt:.2f} d={delta_val:+.2f} | acc fwd={fwd_acc_1:.1%} cor={corr_acc_1:.1%} ad={acc_d_1:+.1%} | win={win_rate:.1%} harm={harm_rate:.1%}")
                        if h > 1:
                            for i in range(2, h+1):
                                fwd_bpt_h = avg.get(f'h{i}_fwd_loss', 0) / LN2
                                corr_bpt_h = avg.get(f'h{i}_corr_loss', 0) / LN2
                                h_delta = fwd_bpt_h - corr_bpt_h
                                fwd_acc_h = avg.get(f'h{i}_fwd_acc', 0)
                                corr_acc_h = avg.get(f'h{i}_corr_acc', 0)
                                acc_d_h = corr_acc_h - fwd_acc_h
                                h_win = avg.get(f'h{i}_win', 0)
                                h_harm = avg.get(f'h{i}_harm', 0)
                                print(f"    MTP +{i}: BPT fwd={fwd_bpt_h:.2f} cor={corr_bpt_h:.2f} d={h_delta:+.2f} | acc fwd={fwd_acc_h:.1%} cor={corr_acc_h:.1%} ad={acc_d_h:+.1%} | win={h_win:.1%} harm={h_harm:.1%}")

                        # Agentic refinement output
                        if avg_iter_metrics:
                            print(f"    Agentic refinement ({config.max_query_rounds} rounds, {config.max_queries_per_round} max queries):")
                            for im in avg_iter_metrics:
                                flag = '[+]' if im['did_help'] > 0.5 else '[-]'
                                n_q = im.get('n_queried', '?')
                                err_r = im.get('error_rate', 0)
                                ep_acc = im.get('err_pred_acc', 0)
                                mtp_str = ""
                                for mh in range(2, h + 1):
                                    hb = im.get(f'h{mh}_bpt')
                                    ha = im.get(f'h{mh}_acc')
                                    if hb is not None:
                                        mtp_str += f"  +{mh}:{hb:.2f}/{ha:.1%}"
                                print(f"      round {im['iteration']}: BPT={im['bpt']:.3f}  d_fwd={im['delta_from_fwd']:+.3f}  d_prev={im['delta_from_prev']:+.3f}  {flag}  halt_p={im['halt_prob']:.2f}  queried={n_q}  err={err_r:.1%}  ep_acc={ep_acc:.1%}{mtp_str}")
                            if halt_predictor is not None:
                                hp_stats = halt_predictor.get_stats()
                                print(f"      Halt predictor: {hp_stats['experience_count']} exp, loss={hp_stats['train_loss']:.4f}, halts={hp_stats['total_halts']}")

                        # Build MTP horizons dict for monitor
                        mtp_data = {
                            '1': {
                                'fwd_bpt': fwd_bpt,
                                'cor_bpt': corr_bpt,
                                'delta': delta_val,
                                'fwd_acc': fwd_acc_1,
                                'corr_acc': corr_acc_1,
                                'win': win_rate,
                                'harm': harm_rate,
                            }
                        }
                        if h > 1:
                            for i in range(2, h + 1):
                                fwd_bpt_h = avg.get(f'h{i}_fwd_loss', 0) / LN2
                                corr_bpt_h = avg.get(f'h{i}_corr_loss', 0) / LN2
                                mtp_data[str(i)] = {
                                    'fwd_bpt': fwd_bpt_h,
                                    'cor_bpt': corr_bpt_h,
                                    'delta': fwd_bpt_h - corr_bpt_h,
                                    'fwd_acc': avg.get(f'h{i}_fwd_acc', 0),
                                    'corr_acc': avg.get(f'h{i}_corr_acc', 0),
                                    'win': avg.get(f'h{i}_win', 0),
                                    'harm': avg.get(f'h{i}_harm', 0),
                                }

                        if monitor:
                            monitor.update(
                                epoch=epoch + 1,
                                global_step=global_step,
                                fwd_bpt=fwd_bpt,
                                corr_bpt=corr_bpt,
                                retro_bpt=avg['retro_bpc'],
                                win_rate=win_rate,
                                harm_rate=harm_rate,
                                fwd_error_rate=avg['fwd_error_rate'],
                                corr_error_rate=avg['corr_error_rate'],
                                retro_coverage=avg['retro_coverage'],
                                perplexity=ppl_now,
                                active_horizon=h,
                                gate_acc=gate_acc,
                                mtp_horizons=mtp_data,
                                total_training_time=current_total_time,
                                total_tokens=total_tokens,
                                iter_metrics=avg_iter_metrics if avg_iter_metrics else None,
                            )

                        running_metrics = {}

                    # Save checkpoint
                    if global_step % args.save_interval == 0:
                        gc.collect()
                        if weight_split:
                            weight_split.reconstruct_for_step()
                        session_elapsed = time.time() - start_time
                        current_total_time = total_training_time + session_elapsed
                        save_path = f"reentrant_step_{global_step}.pt"
                        torch.save(_build_checkpoint(
                            model, optimizer, scaler, multi_heads,
                            config, epoch, global_step, current_total_time,
                            halt_predictor=halt_predictor,
                        ), save_path)
                        if weight_split:
                            weight_split.split_after_step()
                        print(f"  Saved: {save_path}")

                    stop_req, save_req = check_control_commands()
                    if save_req:
                        gc.collect()
                        if weight_split:
                            weight_split.reconstruct_for_step()
                        session_elapsed = time.time() - start_time
                        current_total_time = total_training_time + session_elapsed
                        save_path = f"reentrant_step_{global_step}.pt"
                        torch.save(_build_checkpoint(
                            model, optimizer, scaler, multi_heads,
                            config, epoch, global_step, current_total_time,
                            halt_predictor=halt_predictor,
                        ), save_path)
                        if weight_split:
                            weight_split.split_after_step()
                        print(f"  [save command] Saved: {save_path}")
                    if stop_req:
                        print("\nStop requested, saving...")
                        raise KeyboardInterrupt

    except KeyboardInterrupt:
        print("\nTraining interrupted")

    finally:
        gc.enable()
        loader.stop()

        if weight_split:
            weight_split.reconstruct_for_step()
        save_path = f"reentrant_final_step_{global_step}.pt"
        final_total_time = total_training_time + (time.time() - start_time)
        torch.save(_build_checkpoint(
            model, optimizer, scaler, multi_heads,
            config, epoch, global_step, final_total_time,
            halt_predictor=halt_predictor,
        ), save_path)
        print(f"Saved: {save_path}")
        print(f"  Total training time: {format_time(final_total_time)}")
        print(f"  Total tokens: {global_step * tokens_per_step / 1e9:.2f}B")


if __name__ == "__main__":
    main()
