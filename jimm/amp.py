"""Mixed-precision (AMP) dtype resolution, forward casting, and FP16 loss scaling."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from . import attention
from .models.nfnet import ScaledStdConv
from .models.resnetv2 import StdConv2d
from .models.vision_transformer_hybrid import StdConv2dSame

__all__ = [
    "DynamicLossScale",
    "LossScaleState",
    "forward_with_precision",
    "resolve_amp_dtype",
]

_AMP_LAYERS = (
    nnx.Conv,
    nnx.ConvTranspose,
    nnx.Linear,
    nnx.Einsum,
    ScaledStdConv,
    StdConv2d,
    StdConv2dSame,
    nnx.BatchNorm,
    nnx.LayerNorm,
    nnx.RMSNorm,
    nnx.GroupNorm,
)

_AMP_STRINGS = {
    "": None,
    "none": None,
    "false": None,
    "float32": None,
    "fp32": None,
    "bfloat16": jnp.bfloat16,
    "bf16": jnp.bfloat16,
    "float16": jnp.float16,
    "fp16": jnp.float16,
}

_AMP_DTYPES = {
    jnp.dtype(jnp.float32): None,
    jnp.dtype(jnp.bfloat16): jnp.bfloat16,
    jnp.dtype(jnp.float16): jnp.float16,
}


class LossScaleState(nnx.Variable):
    """Mutable scalar state for dynamic float16 loss scaling."""


class DynamicLossScale(nnx.Module):
    """Dynamic loss scaling for float16 mixed-precision training.

    Scales losses before differentiation, unscales gradients in float32, and
    skips parameter, batch-stat, and optimizer updates whenever any gradient or
    loss is non-finite. State lives on device as scalar arrays so training does
    not incur per-step host synchronizations.
    """

    def __init__(
        self,
        init_scale: float = 2.0**15,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        min_scale: float = 1.0,
        max_scale: float = 2.0**24,
    ):
        if not np.isfinite(init_scale) or init_scale <= 0:
            raise ValueError("init_scale must be finite and positive")
        if not np.isfinite(growth_factor) or growth_factor <= 1.0:
            raise ValueError("growth_factor must be finite and greater than 1")
        if not np.isfinite(backoff_factor) or not 0.0 < backoff_factor < 1.0:
            raise ValueError("backoff_factor must be between 0 and 1 (exclusive)")
        if (
            isinstance(growth_interval, bool)
            or not isinstance(growth_interval, int)
            or growth_interval <= 0
        ):
            raise ValueError("growth_interval must be a positive integer")
        if not np.isfinite(min_scale) or min_scale <= 0:
            raise ValueError("min_scale must be finite and positive")
        if not np.isfinite(max_scale) or max_scale < min_scale:
            raise ValueError("max_scale must be finite and >= min_scale")
        clamped = min(max(float(init_scale), float(min_scale)), float(max_scale))
        self.scale = LossScaleState(jnp.asarray(clamped, jnp.float32))
        self.counter = LossScaleState(jnp.asarray(0, jnp.int32))
        self.growth_factor = float(growth_factor)
        self.backoff_factor = float(backoff_factor)
        self.growth_interval = growth_interval
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)

    def update(self, grads_finite: jax.Array) -> None:
        """Update loss scale and finite-step counter on device."""
        next_counter = jnp.where(grads_finite, self.counter[...] + 1, jnp.int32(0))
        grow = grads_finite & (next_counter >= self.growth_interval)
        grown = jnp.minimum(self.scale[...] * self.growth_factor, self.max_scale)
        backed_off = jnp.maximum(self.scale[...] * self.backoff_factor, self.min_scale)
        self.scale[...] = jnp.where(
            grads_finite, jnp.where(grow, grown, self.scale[...]), backed_off
        )
        self.counter[...] = jnp.where(grow, jnp.int32(0), next_counter)


def _auto_amp_dtype():
    cc = attention.gpu_compute_capability()
    return jnp.float16 if cc is not None and cc < (8, 0) else jnp.bfloat16


def _parse_amp_dtype(value):
    if value is None or value is False:
        return None
    if isinstance(value, str):
        name = value.strip().lower()
        if name == "auto":
            return _auto_amp_dtype()
        if name in _AMP_STRINGS:
            return _AMP_STRINGS[name]
        raise ValueError(f"unsupported AMP dtype: {value!r}")
    try:
        dtype = jnp.dtype(value)
    except TypeError as exc:
        raise ValueError(f"unsupported AMP dtype: {value!r}") from exc
    if dtype in _AMP_DTYPES:
        return _AMP_DTYPES[dtype]
    raise ValueError(f"unsupported AMP dtype: {value!r}")


def resolve_amp_dtype(amp=True, amp_dtype="auto"):
    """Resolve AMP settings into ``jnp.bfloat16``, ``jnp.float16``, or ``None``.

    When ``amp`` is ``True`` and ``amp_dtype`` is ``"auto"``, pre-Ampere GPUs
    (compute capability < 8.0, e.g. Tesla T4 sm_75) select ``jnp.float16`` for
    native FP16 Tensor Cores, while Ampere+ GPUs, TPUs, and CPUs select
    ``jnp.bfloat16``.
    """
    if amp is False or amp is None:
        return None
    return _parse_amp_dtype(amp_dtype if amp is True else amp)


def _compute_dtype(amp):
    if amp is False or amp is None:
        return None
    return jnp.bfloat16 if amp is True else _parse_amp_dtype(amp)


def forward_with_precision(model, images, amp):
    """Run ``model(images)`` under ``amp`` compute precision while keeping FP32 master weights."""
    dtype = _compute_dtype(amp)
    if dtype is None:
        return model(images)
    # Override compute dtypes only. Master parameters and normalization statistics
    # stay in FP32; restoring static attributes also keeps cached NNX graphs valid.
    layers = [
        (node, node.dtype)
        for _, node in nnx.graph.iter_graph(model)
        if isinstance(node, _AMP_LAYERS)
    ]
    try:
        for layer, _ in layers:
            layer.dtype = dtype
        return model(images.astype(dtype)).astype(jnp.float32)
    finally:
        for layer, orig_dtype in layers:
            layer.dtype = orig_dtype


_forward_with_precision = forward_with_precision
