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
