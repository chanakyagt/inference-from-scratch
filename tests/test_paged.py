import pytest

from infer.paged import BlockAllocator


def test_block_allocator_alloc_free_reuse():
    allocator = BlockAllocator(n_blocks=3, block_size=16)
    blocks = [allocator.alloc() for _ in range(3)]
    assert blocks == [0, 1, 2] and allocator.n_free == 0
    with pytest.raises(MemoryError):
        allocator.alloc()
    allocator.free(1)
    with pytest.raises(ValueError):
        allocator.free(1)
    assert allocator.alloc() == 1
