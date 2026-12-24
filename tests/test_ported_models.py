"""Index and partition helpers shared by the timm ports."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from jimm.models import _maxxvit
from jimm.models.hiera import _unroll
from jimm.models.hieradet_sam2 import _bicubic_matrix
from jimm.models.levit import _bias_index
from jimm.models.sequencer import LSTM2d
from jimm.models.tresnet import blur_pool, space_to_depth


def test_window_and_grid_partitions_invert_and_group_pixels():
    x = np.arange(2 * 14 * 14 * 3, dtype=np.float32).reshape(2, 14, 14, 3)
    size = (7, 7)
    windows = _maxxvit._window_partition(x, size)
    grids = _maxxvit._grid_partition(x, size)
    assert windows.shape == grids.shape == (8, 49, 3)
    np.testing.assert_array_equal(_maxxvit._window_reverse(windows, size, 14, 14), x)
    np.testing.assert_array_equal(_maxxvit._grid_reverse(grids, size, 14, 14), x)
    # Windows hold contiguous 7x7 tiles; grid partitions hold every second pixel.
    np.testing.assert_array_equal(windows[1].reshape(7, 7, 3), x[0, :7, 7:])
    np.testing.assert_array_equal(grids[1].reshape(7, 7, 3), x[0, ::2, 1::2])


def test_relative_position_index_matches_swin():
    expected = [[4, 3, 1, 0], [5, 4, 2, 1], [7, 6, 4, 3], [8, 7, 5, 4]]
    np.testing.assert_array_equal(_maxxvit._relative_position_index((2, 2)), expected)


def test_levit_bias_index_uses_absolute_offsets():
    index = _bias_index((3, 3))
    rows, cols = np.divmod(np.arange(9), 3)
    expected = np.abs(rows[:, None] - rows) * 3 + np.abs(cols[:, None] - cols)
    np.testing.assert_array_equal(index, expected)
    strided = _bias_index((3, 3), 2)
    assert strided.shape == (4, 9)
    np.testing.assert_array_equal(strided[1], expected[2])  # query (0, 2)


def test_tresnet_space_to_depth_orders_channels_like_timm():
    x = np.arange(2 * 8 * 8 * 3, dtype=np.float32).reshape(2, 8, 8, 3)
    y = np.asarray(space_to_depth(x))
    assert y.shape == (2, 2, 2, 48)
    # timm channel index: (row offset * 4 + column offset) * C + c
    assert y[1, 1, 0, (2 * 4 + 3) * 3 + 1] == x[1, 4 + 2, 3, 1]


@pytest.mark.parametrize("size", [8, 7])
def test_tresnet_blur_pool_matches_binomial_filter(size):
    x = np.random.default_rng(0).normal(size=(2, size, size, 3)).astype(np.float32)
    taps = np.array([1.0, 2.0, 1.0]) / 4
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")
    out = (size + 1) // 2
    expected = np.zeros((2, out, out, 3), np.float32)
    for i in range(3):
        for j in range(3):
            expected += taps[i] * taps[j] * padded[:, i : i + 2 * out : 2, j : j + 2 * out : 2]
    np.testing.assert_allclose(blur_pool(x), expected, rtol=1e-6, atol=1e-6)


def test_hiera_unroll_turns_2x2_max_pooling_into_a_leading_max():
    x = np.random.default_rng(0).normal(size=(2, 8, 8, 3)).astype(np.float32)
    tokens = np.asarray(_unroll(x.reshape(2, 64, 3), (8, 8), 3))
    pooled = tokens.reshape(2, 4, -1, 3).max(axis=1)
    pooled_map = x.reshape(2, 4, 2, 4, 2, 3).max(axis=(2, 4))
    np.testing.assert_array_equal(
        pooled, np.asarray(_unroll(pooled_map.reshape(2, 16, 3), (4, 4), 2))
    )


def test_hieradet_bicubic_matrix_matches_pytorch():
    # torch.nn.functional.interpolate(mode="bicubic", align_corners=False) weights.
    up = [[1.11025, -0.11025], [0.918, 0.082], [0.5, 0.5], [0.082, 0.918], [-0.11025, 1.11025]]
    np.testing.assert_allclose(_bicubic_matrix(2, 5), up, atol=1e-7)
    down = np.zeros((4, 7))
    down[0, :3] = [0.63964844, 0.42626953, -0.06591797]
    down[1, 1:5] = [-0.07177734, 0.96728516, 0.11474609, -0.01025391]
    down[2] = down[1, ::-1]
    down[3] = down[0, ::-1]
    np.testing.assert_allclose(_bicubic_matrix(7, 4), down, atol=1e-7)
    np.testing.assert_array_equal(_bicubic_matrix(7, 7), np.eye(7))


@pytest.mark.parametrize("shape", [(2, 6, 6, 8), (2, 5, 7, 8)])
def test_sequencer_lstm2d_matches_reference_bilstm(shape):
    layer = LSTM2d(shape[-1], hidden_size=4, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(1), shape, jnp.float32)

    def ref_call(mod, inp):
        B, H, W, C = inp.shape
        v = mod.rnn_v(inp.transpose(0, 2, 1, 3).reshape(B * W, H, C))
        v = v.reshape(B, W, H, -1).transpose(0, 2, 1, 3)
        h = mod.rnn_h(inp.reshape(B * H, W, C)).reshape(B, H, W, -1)
        return mod.fc(jnp.concatenate([v, h], axis=-1))

    with jax.default_matmul_precision("float32"):
        expected = ref_call(layer, x)
        actual = layer(x)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

        expected_grads = nnx.grad(lambda m: jnp.square(ref_call(m, x)).sum())(layer)
        actual_grads = nnx.grad(lambda m: jnp.square(m(x)).sum())(layer)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(nnx.state(actual_grads)), jax.tree.leaves(nnx.state(expected_grads))
    ):
        np.testing.assert_allclose(actual_leaf, expected_leaf, rtol=1e-5, atol=1e-5)


def test_mobilevitv2_linear_self_attention_normalizes_over_patches_with_query_grads():
    from jimm.models.mobilevit import LinearSelfAttention

    attn = LinearSelfAttention(dim=16, rngs=nnx.Rngs(0))
    attn.eval()
    x = jax.random.normal(jax.random.key(0), (2, 4, 9, 16), jnp.float32)

    qkv = attn.qkv(x)
    q, k, v = qkv[..., :1], qkv[..., 1:17], qkv[..., 17:]
    scores = jax.nn.softmax(q, axis=-2)
    context = jnp.sum(k * scores, axis=-2, keepdims=True)
    expected = attn.out_proj(nnx.relu(v) * context)
    np.testing.assert_allclose(attn(x), expected, rtol=1e-5, atol=1e-5)

    # Softmax over the singleton channel axis previously made scores identically 1 and zeroed
    # gradients into the query projection channel (column 0 of qkv.kernel).
    grads = nnx.grad(lambda m: jnp.square(m(x)).sum())(attn)
    assert float(jnp.abs(grads.qkv.kernel[:, 0]).max()) > 1e-4


def test_fp16_l2_norm_and_grn_stay_finite_under_extremes():
    from jimm.models import convnext, csatv2, edgenext, swiftformer

    zeros = jnp.zeros((2, 16, 4, 8), jnp.float16)
    large = jnp.full((2, 16, 4, 8), 500.0, jnp.float16)
    for fn in (edgenext._l2_normalize, swiftformer._l2_normalize):
        out_zero = fn(zeros, axis=1)
        out_large = fn(large, axis=1)
        assert out_zero.dtype == jnp.float16 and bool(jnp.isfinite(out_zero).all())
        assert out_large.dtype == jnp.float16 and bool(jnp.isfinite(out_large).all())

    # 56*56 * 10^2 = 313,600 > float16 max (65,504): GRN must accumulate squares in FP32.
    big_map = jnp.full((1, 56, 56, 16), 10.0, jnp.float16)
    for mod in (convnext.GRN(16), csatv2.GlobalResponseNorm(16)):
        out = mod(big_map)
        assert out.dtype == jnp.float16 and bool(jnp.isfinite(out).all())
        grads = nnx.grad(lambda m: m(big_map).astype(jnp.float32).sum())(mod)
        assert all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves(nnx.state(grads)))


def test_eva_gqa_matches_repeated_kv():
    from jimm.models.eva import EvaAttention

    attn = EvaAttention(
        dim=32,
        num_heads=8,
        qkv_bias=True,
        qkv_fused=False,
        num_prefix=0,
        scale_norm=False,
        rotate_half=False,
        eps=1e-6,
        num_kv_heads=2,
        rngs=nnx.Rngs(0),
    )
    x = jax.random.normal(jax.random.key(2), (2, 17, 32), jnp.float32)
    actual = attn(x)

    q = attn.q_proj(x).reshape(2, 17, 8, 4)
    k = jnp.repeat(attn.k_proj(x).reshape(2, 17, 2, 4), 4, axis=2)
    v = jnp.repeat(attn.v_proj(x).reshape(2, 17, 2, 4), 4, axis=2)
    expected = attn.proj(nnx.dot_product_attention(q, k, v).reshape(2, 17, 32))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
