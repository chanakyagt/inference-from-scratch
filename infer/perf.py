import time

import numpy as np


def benchmark(fn, warmup=3, repeats=10, clock=time.perf_counter):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = clock()
        fn()
        times.append(clock() - start)
    return {"median": float(np.median(times)), "min": min(times), "max": max(times), "repeats": repeats}


def op_cost(flops, bytes_moved):
    return {"flops": flops, "bytes": bytes_moved, "intensity": flops / bytes_moved}


def matmul_cost(m, k, n, bytes_per_element=4):
    return op_cost(2 * m * k * n, (m * k + k * n + m * n) * bytes_per_element)


def elementwise_cost(n_elements, flops_per_element=1, n_inputs=1, bytes_per_element=4):
    return op_cost(n_elements * flops_per_element, (n_inputs + 1) * n_elements * bytes_per_element)


def roofline(cost, peak_flops, peak_bandwidth):
    ridge = peak_flops / peak_bandwidth
    attainable = min(peak_flops, cost["intensity"] * peak_bandwidth)
    bound = "compute" if cost["intensity"] >= ridge else "memory"
    return {"ridge": ridge, "attainable_flops": attainable, "seconds": cost["flops"] / attainable, "bound": bound}


def weight_shapes(config):
    kv_dim = config.n_kv_heads * config.head_dim
    layer_shapes = [(config.dim, config.dim), (config.dim, kv_dim), (config.dim, kv_dim), (config.dim, config.dim),
                    (config.dim, config.hidden_dim), (config.dim, config.hidden_dim), (config.hidden_dim, config.dim)]
    return layer_shapes * config.n_layers + [(config.dim, config.vocab_size)]


def model_matmul_cost(config, n_tokens, bytes_per_element=2):
    costs = [matmul_cost(n_tokens, k, n, bytes_per_element) for k, n in weight_shapes(config)]
    return op_cost(sum(c["flops"] for c in costs), sum(c["bytes"] for c in costs))


def kv_cache_bytes(config, n_tokens, batch_size=1, bytes_per_element=2):
    return 2 * config.n_layers * config.n_kv_heads * config.head_dim * n_tokens * batch_size * bytes_per_element


def max_decode_tokens_per_second(config, peak_bandwidth, context_tokens=0, batch_size=1, weight_bytes=2, kv_bytes=2):
    weights = sum(k * n for k, n in weight_shapes(config)) * weight_bytes
    cache = kv_cache_bytes(config, context_tokens, batch_size, kv_bytes)
    return batch_size * peak_bandwidth / (weights + cache)
