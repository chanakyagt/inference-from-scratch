from collections import OrderedDict

import numpy as np


class BlockAllocator:
    def __init__(self, n_blocks, block_size):
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.free_blocks = list(range(n_blocks - 1, -1, -1))
        self.ref_counts = [0] * n_blocks

    @property
    def n_free(self):
        return len(self.free_blocks)

    def alloc(self):
        if not self.free_blocks:
            raise MemoryError("no free kv blocks")
        block_id = self.free_blocks.pop()
        self.ref_counts[block_id] = 1
        return block_id

    def check_allocated(self, block_id):
        if not 0 <= block_id < self.n_blocks or self.ref_counts[block_id] == 0:
            raise ValueError(f"block {block_id} is not allocated")

    def share(self, block_id):
        self.check_allocated(block_id)
        self.ref_counts[block_id] += 1

    def free(self, block_id):
        self.check_allocated(block_id)
        self.ref_counts[block_id] -= 1
        if self.ref_counts[block_id] == 0:
            self.free_blocks.append(block_id)


class BlockTable:
    def __init__(self, allocator):
        self.allocator = allocator
        self.blocks = []
        self.n_tokens = 0

    def append_tokens(self, n):
        self.n_tokens += n
        while len(self.blocks) * self.allocator.block_size < self.n_tokens:
            self.blocks.append(self.allocator.alloc())

    def slot_mapping(self, positions):
        positions = np.asarray(positions)
        block_size = self.allocator.block_size
        return np.asarray(self.blocks)[positions // block_size] * block_size + positions % block_size

    def fork(self):
        child = BlockTable(self.allocator)
        for block_id in self.blocks:
            self.allocator.share(block_id)
        child.blocks, child.n_tokens = list(self.blocks), self.n_tokens
        return child

    def copy_on_write(self, paged_cache, position):
        index = position // self.allocator.block_size
        block_id = self.blocks[index]
        if self.allocator.ref_counts[block_id] > 1:
            new_block_id = self.allocator.alloc()
            for name in paged_cache:
                paged_cache[name][new_block_id] = paged_cache[name][block_id]
            self.allocator.free(block_id)
            self.blocks[index] = new_block_id

    def release(self):
        for block_id in self.blocks:
            self.allocator.free(block_id)
        self.blocks = []
        self.n_tokens = 0


def init_paged_kv_cache(n_blocks, block_size, n_kv_heads, head_dim):
    shape = (n_blocks, block_size, n_kv_heads, head_dim)
    return {"k": np.zeros(shape, dtype=np.float32), "v": np.zeros(shape, dtype=np.float32)}


def write_paged_kv(paged_cache, slots, k, v):
    n_kv_heads, head_dim = k.shape[0], k.shape[2]
    paged_cache["k"].reshape(-1, n_kv_heads, head_dim)[slots] = k.transpose(1, 0, 2)
    paged_cache["v"].reshape(-1, n_kv_heads, head_dim)[slots] = v.transpose(1, 0, 2)


def gather_paged_kv(paged_cache, table):
    slots = table.slot_mapping(np.arange(table.n_tokens))
    n_kv_heads, head_dim = paged_cache["k"].shape[2:]
    k = paged_cache["k"].reshape(-1, n_kv_heads, head_dim)[slots]
    v = paged_cache["v"].reshape(-1, n_kv_heads, head_dim)[slots]
    return k.transpose(1, 0, 2), v.transpose(1, 0, 2)


def block_hashes(token_ids, block_size):
    hashes, parent_hash = [], None
    for start in range(0, len(token_ids) - block_size + 1, block_size):
        parent_hash = hash((parent_hash, tuple(int(t) for t in token_ids[start:start + block_size])))
        hashes.append(parent_hash)
    return hashes


class PrefixCache:
    def __init__(self, allocator):
        self.allocator = allocator
        self.cached_blocks = OrderedDict()

    def register(self, table, token_ids):
        for block_hash, block_id in zip(block_hashes(token_ids, self.allocator.block_size), table.blocks):
            if block_hash in self.cached_blocks:
                self.cached_blocks.move_to_end(block_hash)
            else:
                self.allocator.share(block_id)
                self.cached_blocks[block_hash] = block_id

    def match(self, table, token_ids):
        for block_hash in block_hashes(token_ids, self.allocator.block_size):
            if block_hash not in self.cached_blocks:
                break
            self.cached_blocks.move_to_end(block_hash)
            block_id = self.cached_blocks[block_hash]
            self.allocator.share(block_id)
            table.blocks.append(block_id)
            table.n_tokens += self.allocator.block_size
        return table.n_tokens

    def evict(self, n_needed):
        for block_hash in list(self.cached_blocks):
            if self.allocator.n_free >= n_needed:
                break
            block_id = self.cached_blocks[block_hash]
            if self.allocator.ref_counts[block_id] == 1:
                del self.cached_blocks[block_hash]
                self.allocator.free(block_id)
        return self.allocator.n_free >= n_needed
