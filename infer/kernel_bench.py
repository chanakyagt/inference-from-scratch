import numpy as np

from infer import cuda, ops
from infer.perf import benchmark


def compare_kernels(size=1024, warmup=3, repeats=10):
    a, b = np.random.default_rng(0).normal(size=(2, size, size)).astype(np.float32)
    cases = {
        "vector_add": (lambda: a.ravel() + b.ravel(), lambda: cuda.vector_add(a.ravel(), b.ravel())),
        "softmax": (lambda: ops.softmax(a), lambda: cuda.softmax(a)),
        "rms_norm": (lambda: ops.rms_norm(a, b[0]), lambda: cuda.rms_norm(a, b[0])),
        "matmul": (lambda: a @ b, lambda: cuda.matmul(a, b)),
    }
    report = {}
    for name, runs in cases.items():
        cpu, gpu = (benchmark(run, warmup, repeats)["median"] for run in runs)
        report[name] = {"numpy": cpu, "cuda": gpu, "speedup": cpu / gpu}
    return report


if __name__ == "__main__":
    for name, row in compare_kernels(size=2048).items():
        print(f"{name:<12}{row['numpy'] * 1e3:9.2f} ms numpy{row['cuda'] * 1e3:9.2f} ms cuda{row['speedup']:8.2f}x")
