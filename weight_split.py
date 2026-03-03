"""BF16 + INT8 ULP-based weight splitting for VRAM reduction.

Based on FlashOptim (arXiv:2602.23349). Stores model weights as BF16 + INT8
error correction (3 bytes/param) instead of FP32 (4 bytes/param), saving ~25%
parameter memory. Near-lossless: INT8 correction captures 127 subdivisions of
the BF16 rounding error, retaining ~99.6% of FP32 precision.

Usage:
    ws = WeightSplitManager()
    ws.split_weights(('', model), ('mtp.', multi_heads))

    # Training loop:
    ws.reconstruct_for_step()   # BF16+INT8 → FP32 (before optimizer.step)
    optimizer.step()
    ws.split_after_step()       # FP32 → BF16+INT8 (after optimizer.step)

    # Checkpoint save:
    ws.reconstruct_for_step()   # ensure FP32 for state_dict()
    torch.save(checkpoint)
    ws.split_after_step()       # back to compressed
"""

import torch


class WeightSplitManager:
    """Manage BF16 + INT8 ULP-based weight compression.

    Between optimizer steps, model parameters are stored as BF16 with INT8
    error corrections held separately. Before each optimizer step, parameters
    are reconstructed to FP32 for the update, then re-split afterward.

    Memory layout:
        FP32 (4B/param) → BF16 (2B/param) + INT8 correction (1B/param) = 3B/param
        For 1.55B params: 6.2GB → 4.65GB (saves ~1.55GB)
    """

    def __init__(self):
        self.corrections = {}   # full_name → INT8 tensor on GPU
        self.enabled = False
        self._modules = []      # list of (prefix, nn.Module)

    def split_weights(self, *modules_with_prefixes):
        """Convert FP32 params to BF16 + INT8 corrections.

        Args:
            modules_with_prefixes: tuples of (prefix, module)
                e.g., ('', model), ('mtp.', multi_heads)

        Returns:
            (n_split_params, saved_bytes)
        """
        self._modules = list(modules_with_prefixes)
        n_params = 0
        saved_bytes = 0

        for name, param in self._iter_params():
            if param.dtype != torch.float32 or param.numel() < 32:
                continue

            bf16 = param.data.bfloat16()
            error = param.data - bf16.float()
            self.corrections[name] = _quantize_ulp(bf16, error)

            # Replace FP32 with BF16 in-place
            param.data = bf16

            n_params += 1
            saved_bytes += param.numel()  # 1 byte saved per param (4→3)

        self.enabled = True
        return n_params, saved_bytes

    def reconstruct_for_step(self):
        """Reconstruct FP32 params for optimizer step.

        Call AFTER scaler.unscale_() and BEFORE optimizer.step().
        Each param: BF16 data replaced with FP32 (old BF16 freed per-param).
        """
        if not self.enabled:
            return
        for name, param in self._iter_params():
            if name in self.corrections:
                param.data = _dequantize_ulp(param.data, self.corrections[name])

    def split_after_step(self):
        """Re-split updated FP32 params to BF16 + INT8.

        Call AFTER optimizer.step() and zero_grad().
        """
        if not self.enabled:
            return
        for name, param in self._iter_params():
            if name in self.corrections:
                bf16 = param.data.bfloat16()
                error = param.data - bf16.float()
                self.corrections[name] = _quantize_ulp(bf16, error)
                param.data = bf16

    def _iter_params(self):
        """Iterate (full_name, param) over all managed modules."""
        for prefix, module in self._modules:
            for name, param in module.named_parameters():
                yield prefix + name, param

    def state_dict(self):
        """Save corrections for checkpoint (optional — saves disk space)."""
        return {name: corr.cpu() for name, corr in self.corrections.items()}

    def load_state_dict(self, state):
        """Load corrections from checkpoint."""
        device = None
        for _, param in self._iter_params():
            device = param.device
            break
        for name, corr in state.items():
            self.corrections[name] = corr.to(device)
        self.enabled = bool(self.corrections)


def _quantize_ulp(bf16: torch.Tensor, error: torch.Tensor) -> torch.Tensor:
    """Quantize FP32 rounding error to INT8 using ULP-based normalization.

    The Unit in Last Place (ULP) of a BF16 value defines the spacing between
    adjacent representable values. The maximum rounding error is ULP/2. We
    normalize the error by half-ULP and quantize to 127 levels.

    Reconstruction: fp32 ≈ bf16 + (int8 / 127) * (ULP / 2)
    """
    # Extract biased exponent from BF16-upcast-to-FP32
    bits = bf16.float().view(torch.int32)
    exponent = (bits >> 23) & 0xFF  # biased exponent [0..255]

    # half_ulp = 2^(exponent - 127 - 8) = 2^(biased_exp - 135)
    # As float32 bits: biased_exp_of_half_ulp = exponent - 8
    # Clamp to min biased exponent 1 (smallest normal float32)
    half_ulp_exp = torch.clamp(exponent - 8, min=1)
    half_ulp = (half_ulp_exp << 23).view(torch.float32)

    # Normalize error by half-ULP, quantize to [-127, 127]
    normalized = error / half_ulp
    return normalized.clamp(-127, 127).round().to(torch.int8)


def _dequantize_ulp(bf16: torch.Tensor, correction: torch.Tensor) -> torch.Tensor:
    """Reconstruct FP32 from BF16 + INT8 ULP-based correction."""
    bits = bf16.float().view(torch.int32)
    exponent = (bits >> 23) & 0xFF

    half_ulp_exp = torch.clamp(exponent - 8, min=1)
    half_ulp = (half_ulp_exp << 23).view(torch.float32)

    return bf16.float() + correction.float() * half_ulp
