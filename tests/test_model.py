import numpy as np

from infer.config import ModelConfig
from infer.model import forward, init_kv_cache, init_weights, transformer_block
from infer.ops import rope_frequencies


def test_init_weights_shapes_and_seed():
    config = ModelConfig()
    weights = init_weights(config, seed=1)
    layer = weights["layers"][0]
    assert len(weights["layers"]) == config.n_layers
    assert weights["embed"].shape == (config.vocab_size, config.dim)
    assert layer["wk"].shape == (config.dim, config.n_kv_heads * config.head_dim)
    assert layer["w_down"].shape == (config.hidden_dim, config.dim)
    assert weights["lm_head"].dtype == np.float32
    np.testing.assert_array_equal(layer["wq"], init_weights(config, seed=1)["layers"][0]["wq"])


def test_transformer_block_residuals_and_causality():
    config = ModelConfig()
    layer = init_weights(config, seed=2)["layers"][0]
    cos, sin = rope_frequencies(config.head_dim, config.max_positions, config.rope_base)
    x = np.random.default_rng(3).standard_normal((6, config.dim)).astype(np.float32)
    out = transformer_block(x, layer, config, cos, sin, np.arange(6))
    assert out.shape == x.shape
    np.testing.assert_allclose(transformer_block(x[:4], layer, config, cos, sin, np.arange(4)), out[:4], rtol=1e-5, atol=1e-6)
    silent = dict(layer, wo=np.zeros_like(layer["wo"]), w_down=np.zeros_like(layer["w_down"]))
    np.testing.assert_array_equal(transformer_block(x, silent, config, cos, sin, np.arange(6)), x)


def test_forward_logits_shape_and_causality():
    config = ModelConfig()
    weights = init_weights(config, seed=4)
    tokens = np.array([5, 17, 200, 3, 42])
    logits = forward(tokens, weights, config)
    assert logits.shape == (5, config.vocab_size)
    np.testing.assert_allclose(forward(tokens[:3], weights, config), logits[:3], rtol=1e-5, atol=1e-6)


def test_kv_cache_prefill_then_decode_matches_full_forward():
    config = ModelConfig()
    weights = init_weights(config, seed=6, std=0.2)
    tokens = np.array([9, 4, 77, 120, 3, 61])
    full = forward(tokens, weights, config)
    cache = init_kv_cache(config)
    np.testing.assert_allclose(forward(tokens[:4], weights, config, cache), full[:4], rtol=1e-4, atol=1e-5)
    for pos in range(4, 6):
        step = forward(tokens[pos : pos + 1], weights, config, cache, start_pos=pos)
        np.testing.assert_allclose(step[0], full[pos], rtol=1e-4, atol=1e-5)


def test_int8_kv_cache_stores_int8_and_tracks_fp32_logits():
    config = ModelConfig()
    weights = init_weights(config, seed=7, std=0.2)
    tokens = np.array([5, 18, 42, 7, 99, 13])
    full = forward(tokens, weights, config)
    cache = init_kv_cache(config, int8=True)
    logits = [forward(tokens[:4], weights, config, cache)]
    for pos in range(4, 6):
        logits.append(forward(tokens[pos : pos + 1], weights, config, cache, start_pos=pos))
    logits = np.concatenate(logits)
    assert cache[0]["k"].dtype == np.int8 and cache[0]["k_scale"].shape == (config.n_kv_heads, config.max_positions, 1)
    assert np.abs(logits - full).max() < 0.05 * np.abs(full).max()
    np.testing.assert_array_equal(logits.argmax(-1), full.argmax(-1))
