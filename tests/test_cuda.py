import numpy as np
import pytest

from infer.cuda import cuda_available, load_kernels, rms_norm, softmax, vector_add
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
