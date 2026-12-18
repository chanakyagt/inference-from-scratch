from infer.perf import benchmark, elementwise_cost, matmul_cost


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
