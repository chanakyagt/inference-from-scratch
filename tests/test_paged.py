import numpy as np
import pytest

from infer.paged import BlockAllocator, BlockTable, gather_paged_kv, init_paged_kv_cache, write_paged_kv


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


def test_paged_kv_write_lands_in_mapped_slots():
    allocator = BlockAllocator(n_blocks=4, block_size=2)
    allocator.alloc()
    table = BlockTable(allocator)
    table.append_tokens(3)
    slots = table.slot_mapping(np.arange(3))
    assert slots.tolist() == [2, 3, 4]
    cache = init_paged_kv_cache(4, 2, n_kv_heads=2, head_dim=3)
    k = np.random.default_rng(0).standard_normal((2, 3, 3)).astype(np.float32)
    write_paged_kv(cache, slots, k, -k)
    assert np.array_equal(cache["k"][1, 1], k[:, 1]) and np.array_equal(cache["v"][2, 0], -k[:, 2])
    assert not cache["k"][0].any() and not cache["k"][2, 1].any()


def test_gather_paged_kv_round_trips_scattered_blocks():
    allocator = BlockAllocator(n_blocks=6, block_size=2)
    other, table = BlockTable(allocator), BlockTable(allocator)
    rng = np.random.default_rng(1)
    k = rng.standard_normal((2, 5, 4)).astype(np.float32)
    cache = init_paged_kv_cache(6, 2, n_kv_heads=2, head_dim=4)
    for position in range(5):
        other.append_tokens(1)
        table.append_tokens(1)
        step = slice(position, position + 1)
        write_paged_kv(cache, table.slot_mapping([position]), k[:, step], 2 * k[:, step])
    gathered_k, gathered_v = gather_paged_kv(cache, table)
    assert table.blocks == [1, 3, 5]
    assert np.array_equal(gathered_k, k) and np.array_equal(gathered_v, 2 * k)
