import pytest

from infer.paged import BlockAllocator, BlockTable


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


def test_block_table_grows_by_block_and_releases():
    allocator = BlockAllocator(n_blocks=4, block_size=4)
    table = BlockTable(allocator)
    table.append_tokens(5)
    assert table.blocks == [0, 1]
    table.append_tokens(3)
    assert table.blocks == [0, 1] and table.n_tokens == 8
    table.append_tokens(1)
    assert table.blocks == [0, 1, 2]
    table.release()
    assert allocator.n_free == 4 and table.blocks == []
