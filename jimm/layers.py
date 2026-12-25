"""Shared reusable neural network layers and mixins for JAX/Flax NNX models.

Layout Convention:
  - All convolution and spatial feature maps follow the NHWC convention:
    (Batch, Height, Width, Channels).
  - Dense token sequences follow BNC: (Batch, Num_Tokens, Channels).
  - DropPath and BatchNorm modes automatically switch via `model.train()` and `model.eval()`.
"""

import jax
import jax.numpy as jnp
from flax import nnx

from .conv import conv_general_dilated, use_fast_grouped_conv_grads

__all__ = [
    "BatchNorm",
    "ClassifierMixin",
    "ConvBNAct",
    "DropPath",
    "Mlp",
    "PatchEmbed",
    "SqueezeExcite",
    "conv_general_dilated",
    "create_act_layer",
    "drop_path",
    "gelu",
    "global_pool_nhwc",
    "hswish",
    "make_divisible",
    "relu6",
    "use_fast_grouped_conv_grads",
]


def gelu(x: jax.Array) -> jax.Array:
    """Exact erf-based GELU, matching timm/PyTorch ``nn.GELU()``.

    ``nnx.gelu`` defaults to the tanh approximation, which breaks numerical
    parity when loading timm/PyTorch checkpoints.
    """
    return nnx.gelu(x, approximate=False)


class BatchNorm(nnx.BatchNorm):
    """Batch normalization with timm/PyTorch running-statistics momentum.

    PyTorch's ``momentum=0.1`` update corresponds to Flax ``momentum=0.9``.
    Flax's default of 0.99 averages over about 100 steps, so evaluation-mode
    statistics lag the trained weights on short epochs and small datasets.
    """

    def __init__(self, num_features: int, *, momentum: float = 0.9, **kwargs):
        super().__init__(num_features, momentum=momentum, **kwargs)

    def __call__(self, x, use_running_average=None, *, mask=None):
        dtype = self.dtype
        running = self.use_running_average if use_running_average is None else use_running_average
        if running and dtype is not None and jnp.dtype(dtype).itemsize < 4:
            # Invert running variance in FP32 so small variances do not quantize before rsqrt,
            # then apply the affine transform in AMP dtype (also avoids an XLA:CPU fusion bug).
            acc = jnp.promote_types(dtype, jnp.float32)
            feature_axes = (self.axis,) if isinstance(self.axis, int) else tuple(self.axis)
            feature_axes = tuple(ax % x.ndim for ax in feature_axes)
            shape = [x.shape[i] if i in feature_axes else 1 for i in range(x.ndim)]
            inv = jax.lax.rsqrt(self.var[...].astype(acc) + self.epsilon)
            if self.scale is not None:
                inv = inv * self.scale[...].astype(acc)
            y = (jnp.asarray(x, dtype) - self.mean[...].astype(dtype).reshape(shape)) * inv.astype(
                dtype
            ).reshape(shape)
            if self.bias is not None:
                y = y + self.bias[...].astype(dtype).reshape(shape)
            return y
        return super().__call__(x, use_running_average=use_running_average, mask=mask)


def drop_path(
    x: jax.Array,
    rate: float = 0.0,
    deterministic: bool = False,
    *,
    rng: jax.Array | None = None,
) -> jax.Array:
    """Drop paths (Stochastic Depth) per sample."""
    if rate == 0.0 or deterministic:
        return x
    if rate >= 1.0:
        return jnp.zeros_like(x)
    keep_prob = 1.0 - rate
    if rng is None:
        rng = jax.random.key(0)
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    keep = jax.random.bernoulli(rng, keep_prob, shape)
    return jnp.where(keep, x / jnp.asarray(keep_prob, x.dtype), jnp.zeros((), x.dtype))


class DropPath(nnx.Module):
    """Stochastic depth with per-sample keep mask (dimension-agnostic: NHWC or BNC).

    Deterministic behavior is toggled automatically by `model.train()` and `model.eval()`.
    """

    def __init__(self, rate: float = 0.0, *, rngs: nnx.Rngs):
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"rate must be between 0 and 1, got {rate}")
        self.rate = rate
        self.deterministic = False
        # Flatten non-batch axes so Dropout's broadcast_dims=(1,)
        # produces one mask per sample for both 4D feature maps and 3D token sequences.
        self.drop = nnx.Dropout(rate, broadcast_dims=(1,), rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        if self.rate == 0.0 or self.deterministic:
            return x
        shape = x.shape
        return self.drop(x.reshape((shape[0], -1)), deterministic=self.deterministic).reshape(shape)


class PatchEmbed(nnx.Module):
    """Convolutional patch embedding layer converting images (B, H, W, C) to (B, H', W', embed_dim)."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        *,
        rngs: nnx.Rngs,
    ):
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nnx.Conv(
            in_chans,
            embed_dim,
            kernel_size=(patch_size, patch_size),
            strides=(patch_size, patch_size),
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.proj(x)


class Mlp(nnx.Module):
    """Multi-Layer Perceptron (Feed-Forward Network) block with GELU and dropout."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        drop: float = 0.0,
        *,
        kernel_init=None,
        out_kernel_init=None,
        bias_init=None,
        rngs: nnx.Rngs,
    ):
        """Optional initializers override Flax's defaults (``out_kernel_init`` for fc2)."""
        hidden_dim = hidden_dim or dim
        init = {}
        if kernel_init is not None:
            init["kernel_init"] = kernel_init
        if bias_init is not None:
            init["bias_init"] = bias_init
        out_init = init if out_kernel_init is None else {**init, "kernel_init": out_kernel_init}
        self.fc1 = nnx.Linear(dim, hidden_dim, **init, rngs=rngs)
        self.fc2 = nnx.Linear(hidden_dim, dim, **out_init, rngs=rngs)
        self.drop = nnx.Dropout(drop, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.drop(self.fc2(self.drop(gelu(self.fc1(x)))))


# Native Flax NNX activation aliases
hswish = nnx.hard_swish
relu6 = nnx.relu6

_ACTS = {
    "relu": nnx.relu,
    "relu6": nnx.relu6,
    "hswish": nnx.hard_swish,
    "silu": nnx.silu,
    "gelu": gelu,
    "sigmoid": nnx.sigmoid,
    "identity": None,
}


def create_act_layer(act: str = "relu"):
    """Retrieve activation function by name (mirrors timm.layers.create_act_layer)."""
    act_lower = act.lower()
    if act_lower not in _ACTS:
        raise ValueError(f"unsupported activation: {act!r}. Available: {list(_ACTS)}")
    return _ACTS[act_lower]


class ConvBNAct(nnx.Module):
    """Universal CNN block: Convolution -> optional BatchNorm -> optional Activation.

    Operates natively on NHWC tensors with HWIO conv kernel layouts.
    """

    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        kernel: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        groups: int = 1,
        act: str = "relu",
        use_bn: bool = True,
        dilation: int = 1,
        padding: str | None = None,
        *,
        rngs: nnx.Rngs,
    ):
        k = (kernel, kernel) if isinstance(kernel, int) else tuple(kernel)
        s = (stride, stride) if isinstance(stride, int) else tuple(stride)
        if padding is None:
            # PyTorch-style symmetric padding (timm get_padding) instead of Flax's SAME,
            # which pads strided convolutions on the bottom/right only.
            padding = [(((si - 1) + dilation * (ki - 1)) // 2,) * 2 for ki, si in zip(k, s)]
        self.conv = nnx.Conv(
            in_chs,
            out_chs,
            k,
            strides=s,
            padding=padding,
            use_bias=not use_bn,
            feature_group_count=groups,
            kernel_dilation=(dilation, dilation),
            rngs=rngs,
        )
        self.bn = BatchNorm(out_chs, rngs=rngs) if use_bn else None
        self.act = create_act_layer(act)

    def __call__(self, x: jax.Array) -> jax.Array:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        return x if self.act is None else self.act(x)


def make_divisible(
    value: float, divisor: int = 8, min_value: int | None = None, round_limit: float = 0.9
) -> int:
    """Round channels to a multiple of ``divisor`` as timm does.

    Rounding down stays above ``round_limit`` times ``value`` (timm's SEModule uses 0).
    """
    min_value = min_value or divisor
    rounded = max(min_value, int(value + divisor / 2) // divisor * divisor)
    return rounded + divisor if rounded < round_limit * value else rounded


class SqueezeExcite(nnx.Module):
    """Squeeze-and-Excitation (SE) channel-attention block on NHWC feature maps."""

    def __init__(
        self,
        chs: int,
        rd_ratio: float = 0.25,
        *,
        rd_channels: int | None = None,
        act=nnx.relu,
        gate=nnx.sigmoid,
        rngs: nnx.Rngs,
    ):
        if rd_channels is None:
            try:
                rd_channels = max(int(chs * rd_ratio), 1)
            except (TypeError, ValueError):
                rd_channels = 1
        self.fc1 = nnx.Linear(chs, rd_channels, rngs=rngs)
        self.fc2 = nnx.Linear(rd_channels, chs, rngs=rngs)
        self.act = act
        self.gate = gate

    def __call__(self, x: jax.Array) -> jax.Array:
        s = jnp.mean(x, axis=(1, 2), keepdims=True)
        s = self.gate(self.fc2(self.act(self.fc1(s))))
        return x * s


def global_pool_nhwc(x: jax.Array, pool_type: str = "avg") -> jax.Array:
    """Global spatial pooling over H, W dimensions: (B, H, W, C) -> (B, C).

    Args:
        x: Input tensor of shape (Batch, Height, Width, Channels).
        pool_type: 'avg' for average pooling, 'max' for max pooling, '' for pass-through.
    """
    if pool_type == "avg":
        return jnp.mean(x, axis=(1, 2))
    if pool_type == "max":
        return jnp.max(x, axis=(1, 2))
    if pool_type == "":
        return x
    raise ValueError(f"unsupported pool {pool_type!r}")


class ClassifierMixin:
    """Shared timm-style classification head boilerplate for vision architectures.

    Subclasses configure:
      _classifier_attr: Attribute name of the classifier Linear layer ('fc' for CNNs, 'head' for ViTs).
      _default_global_pool: Default spatial pooling mode ('avg' for CNNs, '' for token models).
    """

    _classifier_attr: str = "fc"
    _default_global_pool: str = "avg"
    default_cfg: dict | None = None

    num_features: int
    head_drop: nnx.Dropout
    num_classes: int
    global_pool: str

    def get_classifier(self) -> nnx.Linear | None:
        """Return the classifier linear layer or None if num_classes=0."""
        return getattr(self, self._classifier_attr)

    def reset_classifier(self, num_classes: int, global_pool: str | None = None) -> None:
        """Reset the classifier head with a new number of classes."""
        if global_pool is None:
            global_pool = self._default_global_pool
        self.num_classes = num_classes
        self.global_pool = global_pool
        if num_classes > 0 and getattr(self, self._classifier_attr) is None:
            raise RuntimeError("cannot re-add classifier to a num_classes=0 model")
        setattr(
            self,
            self._classifier_attr,
            nnx.Linear(self.num_features, num_classes, rngs=nnx.Rngs(0))
            if num_classes > 0
            else None,
        )

    def forward_head(self, x: jax.Array) -> jax.Array:
        """Apply spatial pooling, dropout, and classifier linear projection."""
        x = global_pool_nhwc(x, self.global_pool)
        x = self.head_drop(x)
        fc = getattr(self, self._classifier_attr)
        return fc(x) if fc is not None else x
