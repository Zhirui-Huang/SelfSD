"""
Phase 1 W4A16 quantized linear layer for speculative decoding.

Weight decomposition:  W_full = W_quant + W_residual
  - W_quant  = dequant(INT4(W_full))   →  used by draft tokens
  - W_residual = W_full - W_quant       →  added back for verify tokens

Draft:   y = x @ W_quant.T              (lower precision, fast)
Verify:  y = x @ (W_quant + W_residual).T = x @ W_full.T   (full precision)
"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class QuantizedLinear(nn.Module):
    """
    Drop-in replacement for nn.Linear that stores INT4-quantized weight
    and a FP16 residual.  A class-level verify mask controls which tokens
    receive the residual correction (→ full precision).
    """

    # ---- class-level state, set by the scheduler before each forward ----
    _verify_mask: torch.Tensor | None = None  # [num_tokens] bool, on GPU
    _has_verify_tokens: bool = False  # CPU flag, avoids GPU sync
    _all_verify: bool = False  # CPU flag: all tokens are verify
    _use_cuda_graph: bool = False  # Only True during CUDA Graph capture; False at runtime
    _cuda_graph_draft_mode: bool = False  # During capture: selects w_quant (True) or w_full (False)

    # ---- debug counters (class-level, shared across all instances) ----
    _cnt_graph_draft: int = 0
    _cnt_graph_full: int = 0
    _cnt_eager_draft: int = 0
    _cnt_eager_full: int = 0
    _cnt_eager_mixed: int = 0
    _cnt_no_mask: int = 0

    @classmethod
    def dump_stats(cls):
        total = (cls._cnt_graph_draft + cls._cnt_graph_full +
                 cls._cnt_eager_draft + cls._cnt_eager_full +
                 cls._cnt_eager_mixed + cls._cnt_no_mask)
        if total == 0:
            logger.info("[QuantizedLinear] No forward calls recorded.")
            return
        logger.info(
            f"[QuantizedLinear stats] total_calls={total} | "
            f"graph_draft(w_quant)={cls._cnt_graph_draft} "
            f"graph_full(w_full)={cls._cnt_graph_full} | "
            f"eager_draft(w_quant)={cls._cnt_eager_draft} "
            f"eager_full(w_full)={cls._cnt_eager_full} "
            f"eager_mixed={cls._cnt_eager_mixed} "
            f"no_mask={cls._cnt_no_mask}"
        )

    @classmethod
    def reset_stats(cls):
        cls._cnt_graph_draft = cls._cnt_graph_full = 0
        cls._cnt_eager_draft = cls._cnt_eager_full = 0
        cls._cnt_eager_mixed = cls._cnt_no_mask = 0

    @classmethod
    def set_verify_mask(cls, mask: torch.Tensor | None, has_verify: bool, all_verify: bool = False):
        cls._verify_mask = mask
        cls._has_verify_tokens = has_verify
        cls._all_verify = all_verify

    @classmethod
    def clear_verify_mask(cls):
        cls._verify_mask = None
        cls._has_verify_tokens = False
        cls._all_verify = False

    # ---- instance ----
    def __init__(self, w_quant, w_full, bias, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.w_quant = nn.Parameter(w_quant, requires_grad=False)
        # Cache full-precision weight (w_quant + w_residual) to avoid per-forward addition
        self.register_buffer("w_full", w_full)
        if bias is not None:
            self.bias = nn.Parameter(bias.clone(), requires_grad=False)
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 128) -> "QuantizedLinear":
        """Convert an existing nn.Linear via INT4 round-trip simulation."""
        W = linear.weight.data  # [out, in]
        w_quant = _simulate_int4_quantize(W, group_size)
        # Store w_full directly; w_residual = W - w_quant is computed on-the-fly
        # only in the rare mixed-batch path, saving 1/3 memory.
        bias = linear.bias.data if linear.bias is not None else None
        ql = cls(w_quant, W.clone(), bias, linear.in_features, linear.out_features)

        w_residual_norm = (W - w_quant).norm()
        rel_err = w_residual_norm / W.norm().clamp(min=1e-12)
        logger.debug(
            f"Quantized [{linear.out_features}x{linear.in_features}] "
            f"rel_error={rel_err.item():.6f}"
        )
        return ql

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Under CUDA Graph, the graph is pre-captured with a fixed weight path.
        # Two graph variants exist: one captured with w_full, one with w_quant.
        # The scheduler picks the right graph before replay; here we just follow the flag.
        # NOTE: mixed batches under CUDA Graph use the full graph (w_full).
        # Draft tokens get full precision in this case — a minor simulation inaccuracy
        # that slightly overestimates acceptance rate.
        # if QuantizedLinear._use_cuda_graph:
        #     if QuantizedLinear._cuda_graph_draft_mode:
        #         QuantizedLinear._cnt_graph_draft += 1
        #         return F.linear(x, self.w_quant, self.bias)
        #     QuantizedLinear._cnt_graph_full += 1
        #     return F.linear(x, self.w_full, self.bias)

        # --- Eager mode: correct per-token precision ---
        # Check _all_verify first: when all tokens are verify/normal,
        # the scheduler skips building a GPU mask tensor (optimization),
        # so _verify_mask is intentionally None in that case.
        if QuantizedLinear._all_verify:
            # Pure verify/normal batch → full precision (1 GEMM)
            QuantizedLinear._cnt_eager_full += 1
            return F.linear(x, self.w_full, self.bias)

        mask = QuantizedLinear._verify_mask
        if mask is None:
            # The scheduler should always set a verify mask in quantized mode, even if it's all False (no verify tokens).
            assert QuantizedLinear._use_cuda_graph, "QuantizedLinear forward called without verify mask set."
            # No mask (e.g. BaseScheduler / non-speculative) → full precision
            QuantizedLinear._cnt_no_mask += 1
            return F.linear(x, self.w_full, self.bias)

        if not QuantizedLinear._has_verify_tokens:
            # Pure draft batch → quantized weight (1 GEMM)
            QuantizedLinear._cnt_eager_draft += 1
            return F.linear(x, self.w_quant, self.bias)

        # Mixed batch: draft tokens use w_quant, verify tokens use w_full.
        QuantizedLinear._cnt_eager_mixed += 1
        # 1 full GEMM (w_quant, all tokens) + 1 small GEMM (w_full, verify subset only)
        y = F.linear(x, self.w_quant, self.bias)
        y[mask] = F.linear(x[mask], self.w_full, self.bias)
        return y

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, quantized=W4A16"
        )


# ---------------------------------------------------------------------------
# INT4 quantization simulation
# ---------------------------------------------------------------------------

def _simulate_int4_quantize(W: torch.Tensor, group_size: int) -> torch.Tensor:
    """
    Simulate per-group asymmetric INT4 quantization round-trip.
    Returns a dequantized weight of the same shape and dtype as W.
    """
    out_features, in_features = W.shape
    nbits = 4
    scale_factor = 2**nbits - 1  # 15 for 4 bits

    if in_features % group_size != 0:
        # Fallback: per-tensor quantization for non-divisible sizes
        w_min = W.amin()
        w_max = W.amax()
        scale = ((w_max - w_min) / scale_factor).clamp(min=1e-8)
        W_int = ((W - w_min) / scale).round().clamp(0, scale_factor)
        return (W_int * scale + w_min).to(W.dtype)

    num_groups = in_features // group_size
    W_grouped = W.reshape(out_features, num_groups, group_size)

    w_min = W_grouped.amin(dim=-1, keepdim=True)
    w_max = W_grouped.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / scale_factor).clamp(min=1e-8)

    W_int = ((W_grouped - w_min) / scale).round().clamp(0, scale_factor)
    W_dequant = W_int * scale + w_min

    return W_dequant.reshape(out_features, in_features).to(W.dtype)
