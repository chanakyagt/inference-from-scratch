import numpy as np

from infer.quant import dequantize_int8, int8_matmul, quantize_int8


def test_int8_per_channel_roundtrip_within_half_step():
    w = np.random.default_rng(0).standard_normal((64, 16)).astype(np.float32) * np.arange(1, 17)
    w[:, 3] = 0
    q, scale = quantize_int8(w)
    assert q.dtype == np.int8 and scale.shape == (1, 16)
    assert np.abs(q).max(axis=0)[np.arange(16) != 3].min() == 127
    assert np.all(np.abs(dequantize_int8(q, scale) - w) <= scale / 2 + 1e-6)


def test_int8_matmul_matches_dequantized_and_fp32():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((5, 64)).astype(np.float32)
    w = rng.standard_normal((64, 32)).astype(np.float32)
    q, scale = quantize_int8(w)
    out = int8_matmul(x, q, scale)
    assert out.dtype == np.float32 and out.shape == (5, 32)
    np.testing.assert_allclose(out, x @ dequantize_int8(q, scale), rtol=1e-5, atol=1e-5)
    assert np.abs(out - x @ w).max() < 0.05 * np.abs(x @ w).max()
