from infer.config import ModelConfig
from infer.perf import (benchmark, elementwise_cost, kv_cache_bytes, matmul_cost, max_decode_tokens_per_second,
                        model_matmul_cost, roofline)


def test_benchmark_runs_warmup_then_reports_median_of_repeats():
    calls = []
    ticks = iter([0, 1, 1, 4, 4, 6])
    result = benchmark(lambda: calls.append(1), warmup=2, repeats=3, clock=lambda: next(ticks))
    assert len(calls) == 5
    assert result == {"median": 2.0, "min": 1, "max": 3, "repeats": 3}


def test_arithmetic_intensity_of_matmul_and_elementwise_ops():
    square = matmul_cost(64, 64, 64)
    assert square["flops"] == 2 * 64**3 and square["intensity"] == 64 / 6
    assert matmul_cost(1, 4096, 4096, bytes_per_element=2)["intensity"] < 1.01
    assert matmul_cost(512, 4096, 4096, bytes_per_element=2)["intensity"] > 300
    assert elementwise_cost(1000, n_inputs=2)["intensity"] == 1 / 12


def test_roofline_puts_prefill_compute_bound_and_decode_memory_bound():
    config = ModelConfig(vocab_size=32000, dim=4096, n_layers=2, n_heads=32, n_kv_heads=8, hidden_dim=14336)
    prefill = roofline(model_matmul_cost(config, 512), peak_flops=88e12, peak_bandwidth=288e9)
    decode = roofline(model_matmul_cost(config, 1), peak_flops=88e12, peak_bandwidth=288e9)
    assert prefill["bound"] == "compute" and prefill["attainable_flops"] == 88e12
    assert decode["bound"] == "memory" and decode["attainable_flops"] < 288e9 * 1.01
    assert decode["seconds"] * 512 > prefill["seconds"]


def test_kv_cache_bytes_scales_with_tokens_batch_and_dtype():
    config = ModelConfig(vocab_size=32000, dim=4096, n_layers=32, n_heads=32, n_kv_heads=8, hidden_dim=14336)
    assert kv_cache_bytes(config, 1) == 128 * 1024
    assert kv_cache_bytes(config, 8192, batch_size=4) == 4 * 2**30
    assert kv_cache_bytes(config, 100, bytes_per_element=1) * 2 == kv_cache_bytes(config, 100)
    mha = ModelConfig(vocab_size=32000, dim=4096, n_layers=32, n_heads=32, n_kv_heads=32, hidden_dim=14336)
    assert kv_cache_bytes(mha, 100) == 4 * kv_cache_bytes(config, 100)


def test_decode_upper_bound_follows_bytes_read_per_step():
    config = ModelConfig(vocab_size=32000, dim=4096, n_layers=32, n_heads=32, n_kv_heads=8, hidden_dim=14336)
    fp16 = max_decode_tokens_per_second(config, 288e9)
    assert 20 < fp16 < 21
    assert max_decode_tokens_per_second(config, 288e9, weight_bytes=0.5) == 4 * fp16
    long_context = max_decode_tokens_per_second(config, 288e9, context_tokens=8192)
    batched = max_decode_tokens_per_second(config, 288e9, context_tokens=8192, batch_size=8)
    assert long_context < fp16 and long_context < batched < 8 * long_context
