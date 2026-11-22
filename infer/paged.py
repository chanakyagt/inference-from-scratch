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

    def release(self):
        for block_id in self.blocks:
            self.allocator.free(block_id)
        self.blocks = []
        self.n_tokens = 0
