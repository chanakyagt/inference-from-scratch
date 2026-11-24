import numpy as np


class BlockAllocator:
    def __init__(self, n_blocks, block_size):
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.free_blocks = list(range(n_blocks - 1, -1, -1))

    @property
    def n_free(self):
        return len(self.free_blocks)

    def alloc(self):
        if not self.free_blocks:
            raise MemoryError("no free kv blocks")
        return self.free_blocks.pop()

    def free(self, block_id):
        if not 0 <= block_id < self.n_blocks or block_id in self.free_blocks:
            raise ValueError(f"block {block_id} is not allocated")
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
