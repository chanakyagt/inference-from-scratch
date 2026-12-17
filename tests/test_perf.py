from infer.perf import benchmark


def test_benchmark_runs_warmup_then_reports_median_of_repeats():
    calls = []
    ticks = iter([0, 1, 1, 4, 4, 6])
    result = benchmark(lambda: calls.append(1), warmup=2, repeats=3, clock=lambda: next(ticks))
    assert len(calls) == 5
    assert result == {"median": 2.0, "min": 1, "max": 3, "repeats": 3}
