import numpy as np

from infer.paged import gather_paged_kv, init_paged_kv_cache, write_paged_kv
from infer.quant import dequantize_int8, quantize_int8
from infer.ops import apply_rope, causal_mask, merge_heads, repeat_kv, rms_norm, rope_frequencies, scaled_dot_product_attention, split_heads, swiglu_mlp


def init_weights(config, seed=0, std=0.02):
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return (rng.standard_normal(shape) * std).astype(np.float32)

    kv_dim = config.n_kv_heads * config.head_dim
    layers = [
        {
            "attn_norm": np.ones(config.dim, dtype=np.float32),
            "wq": normal(config.dim, config.dim),
            "wk": normal(config.dim, kv_dim),
            "wv": normal(config.dim, kv_dim),
            "wo": normal(config.dim, config.dim),
            "mlp_norm": np.ones(config.dim, dtype=np.float32),
            "w_gate": normal(config.dim, config.hidden_dim),
            "w_up": normal(config.dim, config.hidden_dim),
            "w_down": normal(config.hidden_dim, config.dim),
        }
        for _ in range(config.n_layers)
    ]
    return {
        "embed": normal(config.vocab_size, config.dim),
        "layers": layers,
        "final_norm": np.ones(config.dim, dtype=np.float32),
        "lm_head": normal(config.dim, config.vocab_size),
    }


def init_kv_cache(config, int8=False):
    shape = (config.n_kv_heads, config.max_positions, config.head_dim)
    if int8:
        scale_shape = shape[:2] + (1,)
        return [{"k": np.zeros(shape, dtype=np.int8), "v": np.zeros(shape, dtype=np.int8), "k_scale": np.ones(scale_shape, dtype=np.float32), "v_scale": np.ones(scale_shape, dtype=np.float32)} for _ in range(config.n_layers)]
    return [{"k": np.zeros(shape, dtype=np.float32), "v": np.zeros(shape, dtype=np.float32)} for _ in range(config.n_layers)]


def write_kv(layer_cache, positions, k, v):
    if "k_scale" not in layer_cache:
        layer_cache["k"][:, positions] = k
        layer_cache["v"][:, positions] = v
        return layer_cache["k"][:, : positions[-1] + 1], layer_cache["v"][:, : positions[-1] + 1]
    for name, values in (("k", k), ("v", v)):
        layer_cache[name][:, positions], layer_cache[name + "_scale"][:, positions] = quantize_int8(values, axis=-1)
    end = positions[-1] + 1
    return tuple(dequantize_int8(layer_cache[name][:, :end], layer_cache[name + "_scale"][:, :end]) for name in ("k", "v"))


def init_paged_caches(config, n_blocks, block_size):
    return [init_paged_kv_cache(n_blocks, block_size, config.n_kv_heads, config.head_dim) for _ in range(config.n_layers)]


def rope_attention(x, layer, config, cos, sin, positions, layer_cache=None, table=None):
    q = apply_rope(split_heads(x @ layer["wq"], config.n_heads), cos, sin, positions)
    k = apply_rope(split_heads(x @ layer["wk"], config.n_kv_heads), cos, sin, positions)
    v = split_heads(x @ layer["wv"], config.n_kv_heads)
    if table is not None:
        write_paged_kv(layer_cache, table.slot_mapping(positions), k, v)
        k, v = gather_paged_kv(layer_cache, table)
    elif layer_cache is not None:
        k, v = write_kv(layer_cache, positions, k, v)
    n_rep = config.n_heads // config.n_kv_heads
    mask = causal_mask(x.shape[-2], k.shape[-2])
    out = scaled_dot_product_attention(q, repeat_kv(k, n_rep), repeat_kv(v, n_rep), mask)
    return merge_heads(out) @ layer["wo"]


def transformer_block(x, layer, config, cos, sin, positions, layer_cache=None, table=None):
    h = x + rope_attention(rms_norm(x, layer["attn_norm"], config.norm_eps), layer, config, cos, sin, positions, layer_cache, table)
    mlp_in = rms_norm(h, layer["mlp_norm"], config.norm_eps)
    return h + swiglu_mlp(mlp_in, layer["w_gate"], layer["w_up"], layer["w_down"])


def forward(tokens, weights, config, cache=None, start_pos=0, table=None):
    cos, sin = rope_frequencies(config.head_dim, config.max_positions, config.rope_base)
    positions = np.arange(start_pos, start_pos + len(tokens))
    x = weights["embed"][tokens]
    for layer, layer_cache in zip(weights["layers"], cache or [None] * config.n_layers):
        x = transformer_block(x, layer, config, cos, sin, positions, layer_cache, table)
    return rms_norm(x, weights["final_norm"], config.norm_eps) @ weights["lm_head"]
