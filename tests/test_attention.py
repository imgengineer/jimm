"""Attention dispatch, numerical parity, and gradient regressions."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from jimm import attention


def _squared_sum(fn, operands):
    return jnp.square(fn(*operands)).sum()


def _inputs(query_length, key_length, heads, head_dim, dtype, with_bias):
    keys = jax.random.split(jax.random.key(0), 4)
    query = jax.random.normal(keys[0], (2, query_length, heads, head_dim), dtype)
    key = jax.random.normal(keys[1], (2, key_length, heads, head_dim), dtype)
    value = jax.random.normal(keys[2], key.shape, dtype)
    if with_bias:
        # FP32 relative bias is retained during mixed-precision model execution.
        bias = jax.random.normal(keys[3], (1, heads, query_length, key_length)) * 0.1
        return query, key, value, bias
    return query, key, value


@pytest.mark.parametrize(
    "query_length,key_length,with_bias", [(17, 17, False), (1, 29, False), (13, 13, True)]
)
def test_fp32_attention_preserves_flax_outputs_and_gradients(query_length, key_length, with_bias):
    args = _inputs(query_length, key_length, 3, 24, jnp.float32, with_bias)
    expected = jax.jit(nnx.dot_product_attention)(*args)
    actual = jax.jit(attention.dot_product_attention)(*args)
    np.testing.assert_array_equal(actual, expected)
    for fn in (nnx.dot_product_attention, attention.dot_product_attention):
        grads = jax.jit(jax.grad(functools.partial(_squared_sum, fn)))(args)
        if fn is nnx.dot_product_attention:
            expected_grads = grads
        else:
            for actual_grad, expected_grad in zip(grads, expected_grads):
                np.testing.assert_array_equal(actual_grad, expected_grad)


def test_gpu_bf16_uses_tokamax_auto_backend(monkeypatch):
    calls = []

    def tokamax_attention(query, key, value, *, bias, implementation):
        calls.append(implementation)
        return nnx.dot_product_attention(query, key, value, bias=bias)

    monkeypatch.setattr(attention.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(attention, "_get_tokamax_attention", lambda: tokamax_attention)
    args = _inputs(17, 17, 2, 16, jnp.bfloat16, True)
    actual = jax.jit(attention.dot_product_attention)(*args)
    expected = jax.jit(nnx.dot_product_attention)(*args)
    np.testing.assert_array_equal(actual, expected)
    assert calls == [None]


def test_tokamax_uses_heuristics_unless_autotuning_is_requested():
    import tokamax
    from absl.testing import flagsaver

    attention._get_tokamax_attention.cache_clear()
    try:
        with flagsaver.flagsaver():
            assert attention._get_tokamax_attention() is tokamax.dot_product_attention
            assert tokamax.config.autotuning_cache_miss_fallback.value == "heuristics"
            attention.set_attention_autotuning(True)
            assert tokamax.config.autotuning_cache_miss_fallback.value == "autotune"
            attention.set_attention_autotuning(False)
            assert tokamax.config.autotuning_cache_miss_fallback.value == "heuristics"
    finally:
        attention._get_tokamax_attention.cache_clear()


@pytest.mark.skipif(
    jax.default_backend() != "gpu",
    reason="requires a GPU",
)
@pytest.mark.parametrize(
    "query_length,key_length,head_dim,with_bias",
    [(37, 37, 16, False), (1, 29, 32, False), (31, 31, 24, True), (49, 49, 32, True)],
)
def test_tokamax_outputs_and_all_input_gradients(query_length, key_length, head_dim, with_bias):
    dtype = jnp.bfloat16
    args = _inputs(query_length, key_length, 3, head_dim, dtype, with_bias)
    assert attention._get_tokamax_attention() is not None
    actual = jax.jit(attention.dot_product_attention)(*args)
    expected = jax.jit(nnx.dot_product_attention)(*args)
    tolerance = 0.05
    np.testing.assert_allclose(
        actual.astype(jnp.float32), expected.astype(jnp.float32), rtol=tolerance, atol=tolerance / 5
    )
    actual_grads = jax.jit(
        jax.grad(
            lambda operands: jnp.square(
                attention.dot_product_attention(*operands).astype(jnp.float32)
            ).sum()
        )
    )(args)
    expected_grads = jax.jit(
        jax.grad(
            lambda operands: jnp.square(
                nnx.dot_product_attention(*operands).astype(jnp.float32)
            ).sum()
        )
    )(args)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert bool(jnp.isfinite(actual_grad).all())
        np.testing.assert_allclose(
            actual_grad.astype(jnp.float32),
            expected_grad.astype(jnp.float32),
            rtol=tolerance,
            atol=tolerance,
        )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_attention_supports_value_heads_of_another_width(dtype):
    keys = jax.random.split(jax.random.key(3), 4)
    query = jax.random.normal(keys[0], (2, 5, 3, 8), dtype)
    key = jax.random.normal(keys[1], (2, 7, 3, 8), dtype)
    value = jax.random.normal(keys[2], (2, 7, 3, 16), dtype)
    bias = jax.random.normal(keys[3], (1, 3, 5, 7))
    # Full float32 matmuls; GPUs otherwise default to TF32 for float32 inputs.
    with jax.default_matmul_precision("float32"):
        actual = jax.jit(attention.dot_product_attention)(query, key, value, bias)
    assert actual.shape == (2, 5, 3, 16) and actual.dtype == dtype

    q, k, v = (np.asarray(t, np.float64) for t in (query, key, value))
    logits = np.einsum("bqhd,bkhd->bhqk", q, k) / np.sqrt(8) + np.asarray(bias, np.float64)
    weights = np.exp(logits - logits.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    expected = np.einsum("bhqk,bkhd->bqhd", weights, v)
    tolerance = 1e-5 if dtype == jnp.float32 else 0.05
    np.testing.assert_allclose(
        np.asarray(actual, np.float64), expected, rtol=tolerance, atol=tolerance
    )


def test_gpu_compute_capability_parsing(monkeypatch):
    class FakeDevice:
        def __init__(self, cc):
            self.compute_capability = cc

    monkeypatch.setattr(attention.jax, "default_backend", lambda: "cpu")
    assert attention.gpu_compute_capability() is None

    monkeypatch.setattr(attention.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(attention.jax, "devices", lambda: [FakeDevice("7.5")])
    assert attention.gpu_compute_capability() == (7, 5)
    monkeypatch.setattr(attention.jax, "devices", lambda: [FakeDevice("12.0")])
    assert attention.gpu_compute_capability() == (12, 0)
    monkeypatch.setattr(attention.jax, "devices", lambda: [FakeDevice(None)])
    assert attention.gpu_compute_capability() is None


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_ampere_gpu_uses_tokamax_auto_for_bf16_and_fp16(monkeypatch, dtype):
    tokamax_calls, flax_calls = [], []

    def tokamax_attention(query, key, value, *, bias, implementation):
        tokamax_calls.append(implementation)
        return attention._xla_attention(query, key, value, bias)

    def flax_attention(query, key, value, *, bias=None):
        flax_calls.append(query.shape)
        return attention._xla_attention(query, key, value, bias)

    monkeypatch.setattr(attention.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(attention, "gpu_compute_capability", lambda: (8, 0))
    monkeypatch.setattr(attention, "_get_tokamax_attention", lambda: tokamax_attention)
    monkeypatch.setattr(attention.nnx, "dot_product_attention", flax_attention)
    args = _inputs(17, 17, 2, 16, dtype, True)
    actual = jax.jit(attention.dot_product_attention)(*args)
    expected = jax.jit(attention._xla_attention)(*args)
    np.testing.assert_array_equal(actual, expected)
    assert tokamax_calls == [None] and flax_calls == []


def test_pre_ampere_gpu_dispatches_fp16_xla_or_chunked_and_safe_bf16(monkeypatch):
    tokamax_calls, flax_calls = [], []

    def tokamax_attention(query, key, value, *, bias, implementation):
        tokamax_calls.append(implementation)
        return jnp.zeros_like(query)

    def flax_attention(query, key, value, *, bias=None):
        flax_calls.append(query.shape[1])
        return jnp.zeros_like(query)

    monkeypatch.setattr(attention.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(attention, "gpu_compute_capability", lambda: (7, 5))
    monkeypatch.setattr(attention, "_get_tokamax_attention", lambda: tokamax_attention)
    monkeypatch.setattr(attention.nnx, "dot_product_attention", flax_attention)

    short_fp16 = _inputs(64, 64, 2, 16, jnp.float16, False)
    jax.jit(attention.dot_product_attention)(*short_fp16)
    assert tokamax_calls == [] and flax_calls == [64]

    long_fp16 = _inputs(577, 577, 1, 8, jnp.float16, False)
    jax.jit(attention.dot_product_attention)(*long_fp16)
    assert tokamax_calls == ["xla_chunked"] and flax_calls == [64]

    # Pre-Ampere GPUs (sm_75) lack BF16_BF16_F32 Tensor Core preset; bf16 uses safe XLA path.
    bf16_args = _inputs(17, 17, 2, 16, jnp.bfloat16, True)
    out_bf16 = jax.jit(attention.dot_product_attention)(*bf16_args)
    assert out_bf16.dtype == jnp.bfloat16 and bool(jnp.isfinite(out_bf16).all())
    assert tokamax_calls == ["xla_chunked"] and flax_calls == [64]


def test_cpu_fp16_attention_jits_without_unsupported_dot_preset():
    args = _inputs(17, 17, 2, 16, jnp.float16, True)
    actual = jax.jit(attention.dot_product_attention)(*args)
    assert actual.dtype == jnp.float16 and bool(jnp.isfinite(actual).all())
    grads = jax.jit(
        jax.grad(
            lambda ops: jnp.square(attention.dot_product_attention(*ops).astype(jnp.float32)).sum()
        )
    )(args)
    assert all(bool(jnp.isfinite(g).all()) for g in grads)
