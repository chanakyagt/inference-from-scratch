import time

from infer.metrics import request_metrics
from infer.model import init_paged_caches
from infer.paged import BlockAllocator
from infer.scheduler import Scheduler, Sequence, Status, run_batch


class Engine:
    def __init__(self, weights, config, n_blocks, block_size, max_batch_tokens, chunk_prefill=False, clock=time.perf_counter):
        self.clock = clock
        self.weights = weights
        self.config = config
        self.scheduler = Scheduler(BlockAllocator(n_blocks, block_size), max_batch_tokens, chunk_prefill)
        self.caches = init_paged_caches(config, n_blocks, block_size)
        prefill_limit = config.max_positions if chunk_prefill else max_batch_tokens
        self.max_sequence_tokens = min(config.max_positions, n_blocks * block_size, prefill_limit)

    def generate(self, prompts, max_new_tokens, stop_tokens=()):
        seqs = [Sequence(seq_id, prompt, max_new_tokens, stop_tokens) for seq_id, prompt in enumerate(prompts)]
        for seq in seqs:
            self.scheduler.add(seq)
        token_times = [[] for _ in seqs]
        start = self.clock()
        while self.scheduler.waiting or self.scheduler.running:
            run_batch(self.scheduler.schedule(), self.weights, self.config, self.caches)
            now = self.clock()
            for seq, times in zip(seqs, token_times):
                times.extend([now] * (len(seq.output) - len(times)))
        self.scheduler.retire_finished()
        self.metrics = request_metrics(start, token_times, self.clock())
        return [seq.output for seq in seqs]

    def stream(self, prompt, max_new_tokens, stop_tokens=()):
        seq = Sequence(0, prompt, max_new_tokens, stop_tokens)
        self.scheduler.add(seq)
        n_sent = 0
        try:
            while seq.status is not Status.FINISHED:
                run_batch(self.scheduler.schedule(), self.weights, self.config, self.caches)
                yield from seq.output[n_sent:]
                n_sent = len(seq.output)
        finally:
            if seq.status is Status.RUNNING:
                seq.transition(Status.FINISHED)
            self.scheduler.retire_finished()
