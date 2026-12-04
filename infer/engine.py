from infer.model import init_paged_caches
from infer.paged import BlockAllocator
from infer.scheduler import Scheduler, Sequence, run_batch


class Engine:
    def __init__(self, weights, config, n_blocks, block_size, max_batch_tokens, chunk_prefill=False):
        self.weights = weights
        self.config = config
        self.scheduler = Scheduler(BlockAllocator(n_blocks, block_size), max_batch_tokens, chunk_prefill)
        self.caches = init_paged_caches(config, n_blocks, block_size)

    def generate(self, prompts, max_new_tokens, stop_tokens=()):
        seqs = [Sequence(seq_id, prompt, max_new_tokens, stop_tokens) for seq_id, prompt in enumerate(prompts)]
        for seq in seqs:
            self.scheduler.add(seq)
        while self.scheduler.waiting or self.scheduler.running:
            run_batch(self.scheduler.schedule(), self.weights, self.config, self.caches)
        self.scheduler.retire_finished()
        return [seq.output for seq in seqs]
