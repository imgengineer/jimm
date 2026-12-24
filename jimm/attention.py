"""Shared attention dispatch with Tokamax FlashAttention and pre-Ampere GPU support.

CPU and FP32 retain Flax's attention implementation. On Ampere+ GPUs (sm_80+),
BF16 and FP16 use Tokamax's automatic backend selection with heuristic kernel
configurations and an XLA fallback for unsupported shapes. On pre-Ampere GPUs
(such as Tesla T4, sm_75, where Mosaic/Triton FlashAttention kernels are
unavailable), short sequences use Flax's XLA attention directly without trying
unsupported kernels, while long sequences (``T * S > 512^2``) use Tokamax's
``xla_chunked`` implementation for O(N) memory instead of quadratic attention
matrices. ``set_attention_autotuning(True)`` benchmarks candidate kernels for
every new shape on Ampere+ GPUs: about 1-2% faster steps, but minutes of extra
compilation for models with many attention shapes.
"""

from functools import cache

import jax
import jax.numpy as jnp
from flax import nnx

_CHUNKED_ATTENTION_ELEMENTS = 512 * 512


def gpu_compute_capability(device=None) -> tuple[int, int] | None:
    """Return ``(major, minor)`` CUDA compute capability of the active GPU, or ``None``."""
    if device is None:
        if jax.default_backend() != "gpu":
            return None
        devices = jax.devices()
        if not devices:
            return None
        device = devices[0]
    cc = getattr(device, "compute_capability", None)
    if cc is None:
        return None
    parts = str(cc).split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return None
    return (major, minor)


@cache
def _get_tokamax_attention():
    # Import only after device/distributed initialization, when a GPU call needs it.
    import tokamax

    return tokamax.dot_product_attention


def set_attention_autotuning(enabled: bool) -> None:
    """Autotune Tokamax kernels for new attention shapes, or use heuristic configurations.

    The policy applies to forward and backward kernels compiled afterwards in this
    process; explicit Tokamax flag or context overrides still take precedence.
    """
    import tokamax  # noqa: F401  (defines the Tokamax flags)
    from absl import flags

    policy = "autotune" if enabled else "heuristics"
    flags.FLAGS.set_default("tokamax_autotuning_cache_miss_fallback", policy)


def _xla_attention(query, key, value, bias=None):
    """XLA attention with float32 logits/softmax and platform-default dot precision.

    Handles differing value head widths (as in LeViT), grouped-query attention,
    and platform/dtype pairs where ``jax.nn.dot_product_attention`` requests an
    unsupported explicit ``DotAlgorithmPreset`` under ``jax.jit`` (``float16`` on
    CPU/TPU and ``bfloat16`` on pre-Ampere GPUs).
    """
    if key.shape[2] != query.shape[2]:
        repeats = query.shape[2] // key.shape[2]
        key = jnp.repeat(key, repeats, axis=2)
        value = jnp.repeat(value, repeats, axis=2)
    logits = jnp.einsum("bqhd,bkhd->bhqk", query, key, preferred_element_type=jnp.float32)
    logits = logits * query.shape[-1] ** -0.5
    if bias is not None:
        logits = logits + bias
    weights = jax.nn.softmax(logits, axis=-1).astype(value.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", weights, value)


def dot_product_attention(query, key, value, bias=None):
    """Attend to BTHD tensors, preserving Flax's scale and bias conventions.

    Value heads may differ in width from query/key heads (as in LeViT); those
    calls use a float32-softmax XLA implementation.
    """
    if value.shape[-1] != query.shape[-1]:
        return _xla_attention(query, key, value, bias)
    backend = jax.default_backend()
    uniform_half = (
        query.dtype in (jnp.bfloat16, jnp.float16) and query.dtype == key.dtype == value.dtype
    )
    if uniform_half and backend == "gpu":
        cc = gpu_compute_capability()
        if cc is not None and cc < (8, 0):
            if query.dtype == jnp.bfloat16:
                return _xla_attention(query, key, value, bias)
            if query.shape[1] * key.shape[1] > _CHUNKED_ATTENTION_ELEMENTS:
                return _get_tokamax_attention()(
                    query, key, value, bias=bias, implementation="xla_chunked"
                )
            return nnx.dot_product_attention(query, key, value, bias=bias)
        return _get_tokamax_attention()(query, key, value, bias=bias, implementation=None)
    if query.dtype == jnp.float16 and backend != "gpu":
        return _xla_attention(query, key, value, bias)
    return nnx.dot_product_attention(query, key, value, bias=bias)
