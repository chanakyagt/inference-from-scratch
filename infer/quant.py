import numpy as np


def quantize_int8(w, axis=0):
    scale = np.abs(w).max(axis=axis, keepdims=True) / 127.0
    scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
    return np.clip(np.round(w / scale), -127, 127).astype(np.int8), scale


def dequantize_int8(q, scale):
    return q.astype(np.float32) * scale


def int8_matmul(x, q, scale):
    return (x.astype(np.float32) @ q.astype(np.float32)) * scale


def quantize_int4(w, group_size=32):
    n_in, n_out = w.shape
    groups = w.reshape(n_in // group_size, group_size, n_out)
    scale = np.abs(groups).max(axis=1, keepdims=True) / 7.0
    scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
    q = np.clip(np.round(groups / scale), -8, 7).astype(np.int8)
    return q.reshape(n_in, n_out), scale[:, 0]


def pack_int4(q):
    nibbles = (q + 8).astype(np.uint8)
    return nibbles[0::2] | (nibbles[1::2] << 4)


def unpack_int4(packed):
    low = (packed & 0x0F).astype(np.int8) - 8
    high = (packed >> 4).astype(np.int8) - 8
    return np.stack([low, high], axis=1).reshape(-1, packed.shape[1])


def dequantize_int4(packed, scale, group_size=32):
    q = unpack_int4(packed).astype(np.float32)
    return q * np.repeat(scale, group_size, axis=0)


def int4_matmul(x, packed, scale, group_size=32):
    return x.astype(np.float32) @ dequantize_int4(packed, scale, group_size)


def error_report(approx, exact):
    abs_error = np.abs(approx.astype(np.float32) - exact.astype(np.float32))
    return {"max_abs": float(abs_error.max()), "max_rel": float(abs_error.max() / max(np.abs(exact).max(), 1e-12))}
