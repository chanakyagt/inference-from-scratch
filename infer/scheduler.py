from collections import deque
from enum import Enum

import numpy as np

from infer.model import forward
from infer.paged import BlockTable


class Status(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FINISHED = "finished"


ALLOWED_TRANSITIONS = {
    Status.WAITING: {Status.RUNNING},
    Status.RUNNING: {Status.PREEMPTED, Status.FINISHED},
    Status.PREEMPTED: {Status.RUNNING},
    Status.FINISHED: set(),
}


class Sequence:
    def __init__(self, seq_id, prompt, max_new_tokens, stop_tokens=()):
        self.seq_id = seq_id
        self.prompt = list(prompt)
        self.output = []
        self.max_new_tokens = max_new_tokens
        self.stop_tokens = set(stop_tokens)
        self.status = Status.WAITING

    @property
    def tokens(self):
        return self.prompt + self.output

    def transition(self, status):
        if status not in ALLOWED_TRANSITIONS[self.status]:
            raise ValueError(f"cannot move from {self.status.value} to {status.value}")
        self.status = status

    def append_token(self, token):
        self.output.append(token)
        if token in self.stop_tokens or len(self.output) >= self.max_new_tokens:
            self.transition(Status.FINISHED)


class Scheduler:
    def __init__(self, allocator, max_batch_tokens, chunk_prefill=False):
        self.allocator = allocator
        self.max_batch_tokens = max_batch_tokens
        self.chunk_prefill = chunk_prefill
        self.waiting = deque()
        self.running = []

    def add(self, seq):
        self.waiting.append(seq)

    def retire_finished(self):
        finished = [seq for seq in self.running if seq.status is Status.FINISHED]
        for seq in finished:
            seq.table.release()
        self.running = [seq for seq in self.running if seq.status is not Status.FINISHED]
        return finished

    def blocks_needed(self, seq, n_tokens):
        return -(-(seq.table.n_tokens + n_tokens) // self.allocator.block_size) - len(seq.table.blocks)

    def preempt(self, seq):
        self.running.remove(seq)
        seq.table.release()
        seq.transition(Status.PREEMPTED)
        self.waiting.appendleft(seq)

    def schedule(self):
        self.retire_finished()
        batch = []
        budget = self.max_batch_tokens
        scheduled = 0
        while scheduled < len(self.running):
            seq = self.running[scheduled]
            n_tokens = min(len(seq.tokens) - seq.table.n_tokens, budget)
            if self.blocks_needed(seq, n_tokens) > self.allocator.n_free:
                self.preempt(self.running[-1])
                continue
            scheduled += 1
            if n_tokens > 0:
                seq.table.append_tokens(n_tokens)
                batch.append((seq, n_tokens))
                budget -= n_tokens
        while self.waiting and budget > 0:
            seq = self.waiting[0]
            n_tokens = len(seq.tokens)
            n_blocks = -(-n_tokens // self.allocator.block_size)
            if n_blocks > self.allocator.n_free or (n_tokens > budget and not self.chunk_prefill):
                break
            n_tokens = min(n_tokens, budget)
            self.waiting.popleft()
            seq.table = BlockTable(self.allocator)
            seq.table.append_tokens(n_tokens)
            seq.transition(Status.RUNNING)
            self.running.append(seq)
            batch.append((seq, n_tokens))
            budget -= n_tokens
        return batch


def run_batch(batch, weights, config, paged_caches):
    for seq, n_tokens in batch:
        start_pos = seq.table.n_tokens - n_tokens
        logits = forward(np.array(seq.tokens[start_pos : seq.table.n_tokens]), weights, config, paged_caches, start_pos, seq.table)
        if seq.table.n_tokens == len(seq.tokens):
            seq.append_token(int(np.argmax(logits[-1])))
