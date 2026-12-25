import numpy as np
import pytest

from infer.cuda import cuda_available, load_kernels, softmax, vector_add
from infer.ops import softmax as numpy_softmax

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
