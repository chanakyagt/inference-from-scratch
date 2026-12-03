import pytest

from infer.config import ModelConfig
from infer.generate import greedy_decode
from infer.model import init_paged_caches, init_weights

from infer.paged import BlockAllocator
from infer.scheduler import Scheduler, Sequence, Status, run_batch


def test_sequence_lifecycle_and_finish_rules():
    seq = Sequence(0, [1, 2, 3], max_new_tokens=3, stop_tokens=[9])
    with pytest.raises(ValueError):
        seq.transition(Status.FINISHED)
    seq.transition(Status.RUNNING)
    seq.append_token(4)
    assert seq.status is Status.RUNNING and seq.tokens == [1, 2, 3, 4]
    seq.transition(Status.PREEMPTED)
    seq.transition(Status.RUNNING)
    seq.append_token(9)
    assert seq.status is Status.FINISHED
    capped = Sequence(1, [1], max_new_tokens=1)
    capped.transition(Status.RUNNING)
    capped.append_token(5)
    assert capped.status is Status.FINISHED


def test_fcfs_scheduler_respects_token_budget_and_order():
    scheduler = Scheduler(BlockAllocator(n_blocks=8, block_size=4), max_batch_tokens=10)
    for seq_id, prompt_len in enumerate([6, 5, 2]):
        scheduler.add(Sequence(seq_id, range(prompt_len), max_new_tokens=4))
    assert [(seq.seq_id, n) for seq, n in scheduler.schedule()] == [(0, 6)]
    scheduler.running[0].append_token(0)
    assert [(seq.seq_id, n) for seq, n in scheduler.schedule()] == [(0, 1), (1, 5), (2, 2)]
    assert scheduler.allocator.n_free == 8 - 2 - 2 - 1


def test_finished_sequence_frees_blocks_for_waiting_one():
    scheduler = Scheduler(BlockAllocator(n_blocks=2, block_size=4), max_batch_tokens=16)
    first, second = Sequence(0, range(8), max_new_tokens=1), Sequence(1, range(4), max_new_tokens=2)
    scheduler.add(first)
    scheduler.add(second)
    assert [seq.seq_id for seq, _ in scheduler.schedule()] == [0]
    first.append_token(7)
    assert [(seq.seq_id, n) for seq, n in scheduler.schedule()] == [(1, 4)]
    assert first.table.blocks == [] and scheduler.allocator.n_free == 1


def test_continuous_batching_matches_greedy_decode():
    config = ModelConfig()
    weights = init_weights(config, seed=5, std=0.2)
    scheduler = Scheduler(BlockAllocator(n_blocks=6, block_size=4), max_batch_tokens=12)
    seqs = [Sequence(0, [1, 2, 3, 4, 5], 6), Sequence(1, [7, 8, 9], 3), Sequence(2, [4, 2, 6, 1, 3, 5, 7], 4)]
    for seq in seqs:
        scheduler.add(seq)
    caches = init_paged_caches(config, n_blocks=6, block_size=4)
    while scheduler.waiting or scheduler.running:
        run_batch(scheduler.schedule(), weights, config, caches)
        scheduler.retire_finished()
    for seq in seqs:
        assert seq.output == greedy_decode(seq.prompt, weights, config, seq.max_new_tokens)


def test_chunked_prefill_splits_long_prompt_and_matches_greedy_decode():
    config = ModelConfig()
    weights = init_weights(config, seed=6, std=0.2)
    scheduler = Scheduler(BlockAllocator(n_blocks=8, block_size=4), max_batch_tokens=4, chunk_prefill=True)
    seqs = [Sequence(0, [3, 1, 4, 1, 5, 9, 2, 6, 5, 3], 3), Sequence(1, [2, 7, 1], 2)]
    for seq in seqs:
        scheduler.add(seq)
    caches = init_paged_caches(config, n_blocks=8, block_size=4)
    chunks = []
    while scheduler.waiting or scheduler.running:
        batch = scheduler.schedule()
        chunks.append([(seq.seq_id, n) for seq, n in batch])
        run_batch(batch, weights, config, caches)
    assert chunks[:3] == [[(0, 4)], [(0, 4)], [(0, 2), (1, 2)]]
    for seq in seqs:
        assert seq.output == greedy_decode(seq.prompt, weights, config, seq.max_new_tokens)


def test_preemption_by_recompute_frees_blocks_and_matches_greedy_decode():
    config = ModelConfig()
    weights = init_weights(config, seed=7, std=0.2)
    scheduler = Scheduler(BlockAllocator(n_blocks=4, block_size=2), max_batch_tokens=16)
    seqs = [Sequence(0, [5, 3, 8], 4), Sequence(1, [2, 9, 4], 4)]
    for seq in seqs:
        scheduler.add(seq)
    caches = init_paged_caches(config, n_blocks=4, block_size=2)
    preempted = []
    while scheduler.waiting or scheduler.running:
        run_batch(scheduler.schedule(), weights, config, caches)
        preempted += [seq.seq_id for seq in scheduler.waiting if seq.status is Status.PREEMPTED]
    assert 1 in preempted and 0 not in preempted
    for seq in seqs:
        assert seq.output == greedy_decode(seq.prompt, weights, config, seq.max_new_tokens)
