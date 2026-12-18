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
