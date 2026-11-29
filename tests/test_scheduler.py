import pytest

from infer.scheduler import Sequence, Status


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
