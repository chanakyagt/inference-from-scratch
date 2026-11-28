import numpy as np
import pytest

from infer.ops import causal_mask, repeat_kv, scaled_dot_product_attention
from infer.paged import BlockAllocator, BlockTable, PrefixCache, gather_paged_kv, init_paged_kv_cache, write_paged_kv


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


def test_paged_attention_matches_contiguous_attention():
    n_heads, n_kv_heads, head_dim, n_tokens, prefill_len = 4, 2, 8, 7, 5
    rng = np.random.default_rng(2)
    q = rng.standard_normal((n_heads, n_tokens, head_dim)).astype(np.float32)
    k = rng.standard_normal((n_kv_heads, n_tokens, head_dim)).astype(np.float32)
    v = rng.standard_normal((n_kv_heads, n_tokens, head_dim)).astype(np.float32)
    allocator = BlockAllocator(n_blocks=8, block_size=2)
    other, table = BlockTable(allocator), BlockTable(allocator)
    cache = init_paged_kv_cache(8, 2, n_kv_heads, head_dim)
    other.append_tokens(3)
    table.append_tokens(prefill_len)
    write_paged_kv(cache, table.slot_mapping(np.arange(prefill_len)), k[:, :prefill_len], v[:, :prefill_len])
    for position in range(prefill_len, n_tokens):
        other.append_tokens(2)
        table.append_tokens(1)
        step = slice(position, position + 1)
        write_paged_kv(cache, table.slot_mapping([position]), k[:, step], v[:, step])
    paged_k, paged_v = (repeat_kv(x, n_heads // n_kv_heads) for x in gather_paged_kv(cache, table))
    paged = scaled_dot_product_attention(q, paged_k, paged_v, causal_mask(n_tokens, n_tokens))
    contiguous_k, contiguous_v = (repeat_kv(x, n_heads // n_kv_heads) for x in (k, v))
    contiguous = scaled_dot_product_attention(q, contiguous_k, contiguous_v, causal_mask(n_tokens, n_tokens))
    assert table.blocks == [2, 3, 4, 7]
    np.testing.assert_allclose(paged, contiguous, atol=1e-6)


def test_fork_shares_blocks_and_copies_on_write():
    allocator = BlockAllocator(n_blocks=4, block_size=2)
    cache = init_paged_kv_cache(4, 2, n_kv_heads=1, head_dim=2)
    k = np.arange(10, dtype=np.float32).reshape(1, 5, 2)
    parent = BlockTable(allocator)
    parent.append_tokens(3)
    write_paged_kv(cache, parent.slot_mapping(np.arange(3)), k[:, :3], k[:, :3])
    child = parent.fork()
    assert child.blocks == [0, 1] and allocator.ref_counts[:2] == [2, 2]
    for table, value in ((parent, k[:, 3:4]), (child, k[:, 4:5])):
        table.append_tokens(1)
        table.copy_on_write(cache, 3)
        write_paged_kv(cache, table.slot_mapping([3]), value, value)
    assert parent.blocks == [0, 2] and child.blocks == [0, 1] and allocator.ref_counts == [2, 1, 1, 0]
    assert np.array_equal(gather_paged_kv(cache, parent)[0], k[:, :4])
    assert np.array_equal(gather_paged_kv(cache, child)[0], np.concatenate([k[:, :3], k[:, 4:5]], axis=1))
    parent.release()
    child.release()
    assert allocator.n_free == 4


def test_prefix_cache_reuses_full_matching_blocks():
    allocator = BlockAllocator(n_blocks=6, block_size=2)
    prefix_cache = PrefixCache(allocator)
    first = BlockTable(allocator)
    first.append_tokens(5)
    prefix_cache.register(first, [1, 2, 3, 4, 5])
    assert len(prefix_cache.cached_blocks) == 2 and allocator.ref_counts[:3] == [2, 2, 1]
    second = BlockTable(allocator)
    assert prefix_cache.match(second, [1, 2, 3, 4, 9, 9]) == 4 and second.blocks == [0, 1]
    third = BlockTable(allocator)
    assert prefix_cache.match(third, [1, 2, 7, 4]) == 2 and third.blocks == [0]
    assert prefix_cache.match(BlockTable(allocator), [3, 4, 1, 2]) == 0
    first.release()
    assert allocator.ref_counts[:3] == [3, 2, 0]


def test_prefix_cache_evicts_least_recently_used_unshared_blocks():
    allocator = BlockAllocator(n_blocks=4, block_size=2)
    prefix_cache = PrefixCache(allocator)
    for token_ids in ([1, 2, 3, 4], [5, 6, 7, 8]):
        table = BlockTable(allocator)
        table.append_tokens(4)
        prefix_cache.register(table, token_ids)
        table.release()
    live = BlockTable(allocator)
    assert prefix_cache.match(live, [1, 2]) == 2 and allocator.n_free == 0
    assert prefix_cache.evict(2) and sorted(allocator.free_blocks) == [1, 2]
    assert not prefix_cache.evict(4) and allocator.n_free == 3
    assert list(prefix_cache.cached_blocks.values()) == [0]
