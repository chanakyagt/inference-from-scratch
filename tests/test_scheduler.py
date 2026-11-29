import pytest

from infer.paged import BlockAllocator
from infer.scheduler import Scheduler, Sequence, Status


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
