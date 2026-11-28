"""Pure-PyTorch NVFP4 fake quantization.

NVFP4 (as used by NVIDIA Model Optimizer and Blackwell tensor cores):
  * values are FP4 E2M1: magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} plus a sign bit
  * every block of 16 contiguous elements (along the input/K dimension) shares
    one scale stored as FP8 E4M3
  * one FP32 per-tensor "global" scale keeps the FP8 block scales in range

Storage cost: 4 bits/value + 8 bits/16 values = 4.5 bits per weight, vs 16 for BF16.

This file is a reference implementation for simulation ("fake quant") on any
device, including CPU. It does not produce packed FP4 kernels; use Model
Optimizer's exporter for a deployable checkpoint.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCK = 16
FP4_MAX = 6.0
FP8_E4M3_MAX = 448.0
_FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_FP4_MID = (_FP4_GRID[1:] + _FP4_GRID[:-1]) / 2  # rounding boundaries

BITS_NVFP4 = 4 + 8 / BLOCK  # 4.5
BITS_BF16 = 16


def round_to_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round to the nearest representable FP4 E2M1 value (input already scaled)."""
    mid = _FP4_MID.to(device=x.device, dtype=x.dtype)
    grid = _FP4_GRID.to(device=x.device, dtype=x.dtype)
    mag = x.abs().clamp(max=FP4_MAX)
    idx = torch.bucketize(mag, mid)
    return grid[idx] * torch.sign(x)


def _to_fp8_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Round a tensor to FP8 E4M3 precision (returned in the input dtype)."""
    return x.clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn).to(x.dtype)


def nvfp4_fake_quant(x: torch.Tensor, global_amax: torch.Tensor | None = None) -> torch.Tensor:
    """Quantize-dequantize ``x`` with NVFP4 along its last dimension.

    The last dimension is padded to a multiple of 16 if needed.
    ``global_amax`` lets callers pass a calibrated amax (e.g. for activations);
    by default the tensor's own amax is used.
    """
    orig_shape, orig_dtype = x.shape, x.dtype
    xf = x.float()
    k = xf.shape[-1]
    pad = (-k) % BLOCK
    if pad:
        xf = F.pad(xf, (0, pad))
    blocks = xf.reshape(-1, BLOCK)

    if global_amax is None:
        global_amax = blocks.abs().amax()
    global_amax = global_amax.float().clamp(min=1e-12)
    # global scale maps the largest block scale onto the FP8 range
    global_scale = global_amax / (FP4_MAX * FP8_E4M3_MAX)

    block_amax = blocks.abs().amax(dim=-1, keepdim=True)
    block_scale = _to_fp8_e4m3(block_amax / FP4_MAX / global_scale)
    scale = (block_scale * global_scale).clamp(min=1e-12)

    q = round_to_e2m1(blocks / scale) * scale
    q = q.reshape(*xf.shape[:-1], k + pad)
    if pad:
        q = q[..., :k]
    return q.reshape(orig_shape).to(orig_dtype)


class _STE(torch.autograd.Function):
    """Straight-through estimator: quantize forward, identity backward."""

    @staticmethod
    def forward(ctx, x):
        return nvfp4_fake_quant(x)

    @staticmethod
    def backward(ctx, g):
        return g


def nvfp4_ste(x: torch.Tensor) -> torch.Tensor:
    return _STE.apply(x)


class NVFP4Linear(nn.Linear):
    """nn.Linear whose weights (and optionally inputs) are NVFP4 fake-quantized.

    The latent full-precision weight stays trainable; the forward pass sees
    quantized values and gradients flow through via the STE. This is the
    student used in quantization-aware distillation (QAD).
    """

    quantize_input: bool = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = nvfp4_ste(self.weight)
        if self.quantize_input:
            x = nvfp4_ste(x)
        return F.linear(x, w, self.bias)


def default_filter(name: str, module: nn.Module) -> bool:
    """Quantize linears inside transformer blocks only, like the NVIDIA card:
    "Only the weights and activations of the linear operators within transformer
    blocks are quantized." Embeddings, lm_head, MoE routers and the vision tower stay BF16.
    """
    if not isinstance(module, nn.Linear):
        return False
    lname = name.lower()
    if "lm_head" in lname or "visual" in lname or "vision" in lname:
        return False
    if lname.endswith(".gate") or lname.endswith("router"):
        return False
    return ".layers." in lname


def quantize_model(model: nn.Module, quantize_input: bool = True, filter_fn=default_filter) -> list[str]:
    """Swap matching nn.Linear modules for NVFP4Linear in place. Returns the swapped names."""
    swapped = []
    for name, module in list(model.named_modules()):
        if type(module) is nn.Linear and filter_fn(name, module):
            module.__class__ = NVFP4Linear
            module.quantize_input = quantize_input
            swapped.append(name)
    return swapped


def size_report(model: nn.Module, filter_fn=default_filter) -> dict:
    """Bytes for a BF16 checkpoint vs an NVFP4 checkpoint of the same model."""
    q_params = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and filter_fn(name, module):
            q_params += module.weight.numel()
    total = 0
    for p in model.parameters():  # parameters() dedups tied weights
        total += p.numel()
    other = total - q_params
    bf16_bytes = total * BITS_BF16 / 8
    nvfp4_bytes = q_params * BITS_NVFP4 / 8 + other * BITS_BF16 / 8
    return {
        "total_params": total,
        "quantized_params": q_params,
        "quantized_fraction": q_params / max(total, 1),
        "bf16_gb": bf16_bytes / 1e9,
        "nvfp4_gb": nvfp4_bytes / 1e9,
        "compression": bf16_bytes / max(nvfp4_bytes, 1),
    }
