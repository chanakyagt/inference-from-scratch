import numpy as np

from infer.quant import dequantize_int4, dequantize_int8, error_report, int4_matmul, int8_matmul, pack_int4, quantize_int4, quantize_int8, unpack_int4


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


def test_int4_group_quant_packs_two_per_byte_and_roundtrips():
    w = np.random.default_rng(2).standard_normal((128, 8)).astype(np.float32)
    w[32:64, 5] = 0
    q, scale = quantize_int4(w, group_size=32)
    assert q.min() >= -8 and q.max() <= 7 and scale.shape == (4, 8)
    dequantized = (q.reshape(4, 32, 8) * scale[:, None, :]).reshape(128, 8)
    assert np.all(np.abs(dequantized - w) <= np.repeat(scale, 32, axis=0) / 2 + 1e-6)
    packed = pack_int4(q)
    assert packed.dtype == np.uint8 and packed.shape == (64, 8)
    np.testing.assert_array_equal(unpack_int4(packed), q)
    np.testing.assert_array_equal(unpack_int4(pack_int4(np.arange(-8, 8, dtype=np.int8).reshape(16, 1))).ravel(), np.arange(-8, 8))


def test_int4_dequant_matmul_matches_unpacked_reference():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((4, 128)).astype(np.float32)
    w = rng.standard_normal((128, 16)).astype(np.float32)
    q, scale = quantize_int4(w, group_size=32)
    packed = pack_int4(q)
    reference = (q.reshape(4, 32, 16) * scale[:, None, :]).reshape(128, 16)
    np.testing.assert_allclose(dequantize_int4(packed, scale, 32), reference, rtol=1e-6)
    out = int4_matmul(x, packed, scale, 32)
    assert out.dtype == np.float32 and out.shape == (4, 16)
    assert np.abs(out - x @ w).max() < 0.2 * np.abs(x @ w).max()


def test_error_report_int4_worse_than_int8():
    w = np.random.default_rng(4).standard_normal((128, 16)).astype(np.float32)
    int8_report = error_report(dequantize_int8(*quantize_int8(w)), w)
    q, scale = quantize_int4(w)
    int4_report = error_report(dequantize_int4(pack_int4(q), scale), w)
    assert error_report(w, w) == {"max_abs": 0.0, "max_rel": 0.0}
    assert 0 < int8_report["max_rel"] < int4_report["max_rel"] < 0.1
