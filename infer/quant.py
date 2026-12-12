import numpy as np


def quantize_int8(w, axis=0):
    scale = np.abs(w).max(axis=axis, keepdims=True) / 127.0
    scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
    return np.clip(np.round(w / scale), -127, 127).astype(np.int8), scale


def dequantize_int8(q, scale):
    return q.astype(np.float32) * scale


def int8_matmul(x, q, scale):
    return (x.astype(np.float32) @ q.astype(np.float32)) * scale
