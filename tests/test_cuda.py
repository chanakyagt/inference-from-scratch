import pytest

from infer.cuda import cuda_available, load_kernels

pytestmark = pytest.mark.skipif(not cuda_available(), reason="needs nvcc and an NVIDIA GPU")


def test_build_and_load_kernel_library():
    assert load_kernels("device").device_count() >= 1
