import numpy as np
import pytest

from infer.cuda import cuda_available, load_kernels, matmul, rms_norm, softmax, vector_add
from infer.kernel_bench import compare_kernels
from infer.ops import rms_norm as numpy_rms_norm, softmax as numpy_softmax

pytestmark = pytest.mark.skipif(not cuda_available(), reason="needs nvcc and an NVIDIA GPU")


def test_build_and_load_kernel_library():
    assert load_kernels("device").device_count() >= 1


@pytest.mark.parametrize("n", [1, 255, 256, 257, 100_003])
def test_vector_add_matches_numpy(n):
    a, b = np.random.default_rng(n).normal(size=(2, n)).astype(np.float32)
    np.testing.assert_array_equal(vector_add(a, b), a + b)


@pytest.mark.parametrize("shape", [(1, 1), (3, 255), (4, 257), (300, 1000), (2, 100_003)])
def test_softmax_matches_numpy(shape):
    x = np.random.default_rng(0).normal(scale=20.0, size=shape) + 500.0
    x = x.astype(np.float32)
    np.testing.assert_allclose(softmax(x), numpy_softmax(x.astype(np.float64)), rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("shape", [(1, 1), (3, 255), (4, 257), (300, 1000), (2, 100_003)])
def test_rms_norm_matches_numpy(shape):
    rng = np.random.default_rng(0)
    x, weight = (rng.normal(size=s).astype(np.float32) for s in (shape, shape[1]))
    expected = numpy_rms_norm(x.astype(np.float64), weight, eps=1e-5)
    np.testing.assert_allclose(rms_norm(x, weight, eps=1e-5), expected, rtol=2e-6)


@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("m, k, n", [(1, 1, 1), (1, 300, 7), (15, 16, 17), (33, 1, 65), (200, 129, 310)])
def test_matmul_matches_numpy(m, k, n, tiled):
    rng = np.random.default_rng(0)
    a, b = (rng.normal(size=s).astype(np.float32) for s in ((m, k), (k, n)))
    exact = a.astype(np.float64) @ b
    bound = (k + 1) * np.finfo(np.float32).eps * (np.abs(a) @ np.abs(b))
    assert np.all(np.abs(matmul(a, b, tiled) - exact) <= bound)


def test_compare_kernels_reports_every_kernel():
    report = compare_kernels(size=64, warmup=1, repeats=3)
    assert set(report) == {"vector_add", "softmax", "rms_norm", "matmul"}
    assert all(row["speedup"] == row["numpy"] / row["cuda"] > 0 for row in report.values())
