"""Fast grouped-convolution gradient helpers for NHWC Flax NNX models."""

from functools import partial

import jax
import jax.numpy as jnp
from flax import nnx

__all__ = [
    "conv_general_dilated",
    "use_fast_grouped_conv_grads",
]

_NHWC = jax.lax.ConvDimensionNumbers((0, 3, 1, 2), (3, 2, 0, 1), (0, 3, 1, 2))


def _depthwise(x, kernel, padding, precision, preferred_element_type):
    return jax.lax.conv_general_dilated(
        x,
        kernel,
        (1, 1),
        padding,
        dimension_numbers=_NHWC,
        feature_group_count=x.shape[-1],
        precision=precision,
        preferred_element_type=preferred_element_type,
    )


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def _full_map_depthwise(x, kernel, padding, precision, preferred_element_type):
    return _depthwise(x, kernel, padding, precision, preferred_element_type)


def _full_map_depthwise_fwd(x, kernel, padding, precision, preferred_element_type):
    return _depthwise(x, kernel, padding, precision, preferred_element_type), (x, kernel)


def _full_map_depthwise_bwd(padding, precision, preferred_element_type, residuals, grad):
    x, kernel = residuals
    _, input_vjp = jax.vjp(
        lambda x: _depthwise(x, kernel, padding, precision, preferred_element_type), x
    )
    (dx,) = input_vjp(grad)
    kh, kw = kernel.shape[:2]
    xp = jnp.pad(x, ((0, 0), *padding, (0, 0)))
    ho, wo = grad.shape[1:3]
    in_dtype = jnp.result_type(xp, grad)
    acc = jnp.promote_types(in_dtype, jnp.float32)
    # Transpose once outside the row loop so each row contracts (ho, B) per channel in one GEMM.
    xp_t = xp.astype(in_dtype).transpose(3, 1, 0, 2)  # (C, hp, B, wp)
    g_t = grad.astype(in_dtype).transpose(3, 1, 0, 2)  # (C, ho, B, wo)
    dw_idx = jnp.arange(kw)[:, None] + jnp.arange(wo)[None, :]
    w_idx = jnp.arange(wo)[None, :]

    def row_grad(dh):
        x_row = jax.lax.dynamic_slice(
            xp_t, (0, dh, 0, 0), (x.shape[-1], ho, x.shape[0], xp.shape[2])
        )
        cross = jax.lax.dot_general(
            x_row,
            g_t,
            (((1, 2), (1, 2)), ((0,), (0,))),
            precision=precision,
            preferred_element_type=acc,
        )
        return cross[:, dw_idx, w_idx].sum(axis=-1).T

    # One row at a time keeps temporary allocations small while avoiding 49 tiny kernel launches.
    dk = jax.lax.map(row_grad, jnp.arange(kh))
    return dx, dk[:, :, None, :].astype(kernel.dtype)


_full_map_depthwise.defvjp(_full_map_depthwise_fwd, _full_map_depthwise_bwd)


def _grouped_conv(x, kernel, strides, padding, groups, precision, preferred_element_type):
    return jax.lax.conv_general_dilated(
        x,
        kernel,
        strides,
        padding,
        dimension_numbers=_NHWC,
        feature_group_count=groups,
        precision=precision,
        preferred_element_type=preferred_element_type,
    )


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5, 6))
def _grouped_conv_cpu(x, kernel, strides, padding, groups, precision, preferred_element_type):
    return _grouped_conv(x, kernel, strides, padding, groups, precision, preferred_element_type)


def _grouped_conv_cpu_fwd(x, kernel, strides, padding, groups, precision, preferred_element_type):
    y = _grouped_conv(x, kernel, strides, padding, groups, precision, preferred_element_type)
    return y, (x, kernel)


def _grouped_conv_cpu_bwd(
    strides, padding, groups, precision, preferred_element_type, residuals, grad
):
    x, kernel = residuals
    _, input_vjp = jax.vjp(
        lambda x: _grouped_conv(
            x, kernel, strides, padding, groups, precision, preferred_element_type
        ),
        x,
    )
    (dx,) = input_vjp(grad)
    b, ho, wo, cout = grad.shape
    kh, kw, cin_g, _ = kernel.shape
    cout_g = cout // groups
    sh, sw = strides
    xp = jnp.pad(x, ((0, 0), *padding, (0, 0)))
    in_dtype = jnp.result_type(xp, grad)
    acc = (
        jnp.promote_types(in_dtype, jnp.float32)
        if preferred_element_type is None
        else preferred_element_type
    )
    # Transpose once to group-leading layout so each kernel row contracts (B, ho, wo)
    # in one batched GEMM per group, bypassing XLA:CPU's slow batch_group_count conv backward.
    xg = xp.astype(in_dtype).reshape(b, xp.shape[1], xp.shape[2], groups, cin_g)
    xg = xg.transpose(3, 0, 1, 2, 4)  # (G, B, hp, wp, cin_g)
    gg = grad.astype(in_dtype).reshape(b, ho, wo, groups, cout_g)
    gg = gg.transpose(3, 0, 1, 2, 4).reshape(groups, b * ho * wo, cout_g)
    rows = []
    for dh in range(kh):
        x_row = xg[:, :, dh : dh + ho * sh : sh, :, :]
        cols = jnp.stack(
            [x_row[:, :, :, dw : dw + wo * sw : sw, :] for dw in range(kw)], axis=-2
        ).reshape(groups, b * ho * wo, kw * cin_g)
        row_dk = jax.lax.dot_general(
            cols,
            gg,
            (((1,), (1,)), ((0,), (0,))),
            precision=precision,
            preferred_element_type=acc,
        )
        rows.append(row_dk.reshape(groups, kw, cin_g, cout_g))
    dk = jnp.stack(rows, axis=0).transpose(0, 2, 3, 1, 4).reshape(kh, kw, cin_g, cout)
    return dx, dk.astype(kernel.dtype)


_grouped_conv_cpu.defvjp(_grouped_conv_cpu_fwd, _grouped_conv_cpu_bwd)


def _phase_dilated_conv(x, kernel, stride, dilation, padding, groups, precision, element_type):
    """Dilated convolution as an undilated one over the input's dilation phases."""
    d = dilation
    conv = partial(
        jax.lax.conv_general_dilated,
        window_strides=(1, 1),
        padding="VALID",
        dimension_numbers=_NHWC,
        feature_group_count=groups,
        precision=precision,
        preferred_element_type=element_type,
    )
    xp = jnp.pad(x, ((0, 0), *padding, (0, 0)))
    if stride == d:  # only phase (0, 0) reaches the strided outputs
        return conv(xp[:, ::d, ::d], kernel)
    b, hp, wp, c = xp.shape
    ho, wo = hp - d * (kernel.shape[0] - 1), wp - d * (kernel.shape[1] - 1)
    m, n = -(-hp // d), -(-wp // d)
    xp = jnp.pad(xp, ((0, 0), (0, m * d - hp), (0, n * d - wp), (0, 0)))
    phases = xp.reshape(b, m, d, n, d, c).transpose(0, 2, 4, 1, 3, 5).reshape(b * d * d, m, n, c)
    y = conv(phases, kernel)
    mo, no = y.shape[1:3]
    y = y.reshape(b, d, d, mo, no, -1).transpose(0, 3, 1, 4, 2, 5)
    return y.reshape(b, d * mo, d * no, -1)[:, :ho, :wo]


def conv_general_dilated(
    lhs,
    rhs,
    window_strides,
    padding,
    lhs_dilation=None,
    rhs_dilation=None,
    dimension_numbers=None,
    feature_group_count=1,
    batch_group_count=1,
    precision=None,
    preferred_element_type=None,
    **kwargs,
):
    """Drop-in ``jax.lax.conv_general_dilated`` avoiding slow grouped-conv kernel gradients.

    XLA lowers some grouped kernel gradients to a grouped convolution with the
    batch folded into the channels, which can be 10-200x slower than the forward
    pass. Four NHWC cases are rerouted:

    - depthwise kernels as large as their input map (a 7x7 kernel on the 7x7 last
      stage of ConvNeXt at 224 px) compute kernel gradients via row-batched ``dot_general``;
    - dilated grouped convolutions with stride 1 or equal to the dilation (SK-ResNeXt)
      run as undilated convolutions over the input's dilation phases;
    - two-group convolutions (CPUBone) run as two half-width convolutions;
    - non-depthwise multi-group convolutions (``groups > 2``, such as RegNet/ResNeXt)
      on CPU compute kernel gradients via row-batched per-group GEMMs, leaving GPU/TPU
      native grouped-conv kernels untouched.

    All other calls go straight to ``lax``.
    """
    strides = tuple(window_strides)
    dilation = tuple(rhs_dilation or (1, 1))
    if (
        lhs.ndim == 4
        and feature_group_count > 1
        and batch_group_count == 1
        and tuple(lhs_dilation or (1, 1)) == (1, 1)
        and kwargs.get("out_sharding") is None
        and jax.lax.conv_dimension_numbers(lhs.shape, rhs.shape, dimension_numbers) == _NHWC
    ):
        window = tuple((k - 1) * d + 1 for k, d in zip(rhs.shape[:2], dilation))
        if isinstance(padding, str):
            padding = jax.lax.padtype_to_pads(lhs.shape[1:3], window, strides, padding)
        padding = tuple(tuple(p) for p in padding)
        depthwise = feature_group_count == lhs.shape[3] == rhs.shape[3] and rhs.shape[2] == 1
        if depthwise and strides == dilation == (1, 1) and lhs.shape[1:3] == rhs.shape[:2]:
            return _full_map_depthwise(lhs, rhs, padding, precision, preferred_element_type)
        if feature_group_count == 2 and not depthwise:
            # Two half-width convolutions train faster than one two-group convolution.
            convs = [
                conv_general_dilated(
                    xs,
                    ks,
                    strides,
                    padding,
                    rhs_dilation=dilation,
                    dimension_numbers=dimension_numbers,
                    precision=precision,
                    preferred_element_type=preferred_element_type,
                )
                for xs, ks in zip(jnp.split(lhs, 2, axis=-1), jnp.split(rhs, 2, axis=-1))
            ]
            return jnp.concatenate(convs, axis=-1)
        d = dilation[0]
        if d > 1 and dilation == (d, d) and strides in ((1, 1), (d, d)):
            return _phase_dilated_conv(
                lhs,
                rhs,
                strides[0],
                d,
                padding,
                feature_group_count,
                precision,
                preferred_element_type,
            )
        if (
            not depthwise
            and feature_group_count > 2
            and dilation == (1, 1)
            and all(lo >= 0 and hi >= 0 for lo, hi in padding)
            and jax.default_backend() == "cpu"
        ):
            return _grouped_conv_cpu(
                lhs,
                rhs,
                strides,
                padding,
                feature_group_count,
                precision,
                preferred_element_type,
            )
    return jax.lax.conv_general_dilated(
        lhs,
        rhs,
        window_strides,
        padding,
        lhs_dilation,
        rhs_dilation,
        dimension_numbers,
        feature_group_count,
        batch_group_count,
        precision,
        preferred_element_type,
        **kwargs,
    )


def use_fast_grouped_conv_grads(model: nnx.Module) -> nnx.Module:
    """Route a model's grouped ``nnx.Conv`` layers through :func:`conv_general_dilated`.

    ``jimm.create_model`` applies this to every model it builds.
    """
    for _, node in nnx.graph.iter_graph(model):
        if (
            isinstance(node, nnx.Conv)
            and node.feature_group_count > 1
            and node.conv_general_dilated is jax.lax.conv_general_dilated
        ):
            node.conv_general_dilated = conv_general_dilated
    return model
