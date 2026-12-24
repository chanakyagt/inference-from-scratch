import numpy as np
import pytest

from infer.cuda import cuda_available, load_kernels, vector_add

pytestmark = pytest.mark.skipif(not cuda_available(), reason="needs nvcc and an NVIDIA GPU")


def test_build_and_load_kernel_library():
    assert load_kernels("device").device_count() >= 1


@pytest.mark.parametrize("n", [1, 255, 256, 257, 100_003])
def test_vector_add_matches_numpy(n):
    a, b = np.random.default_rng(n).normal(size=(2, n)).astype(np.float32)
    np.testing.assert_array_equal(vector_add(a, b), a + b)
