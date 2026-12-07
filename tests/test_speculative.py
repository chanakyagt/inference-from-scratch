from infer.config import ModelConfig
from infer.generate import greedy_decode
from infer.model import init_weights
from infer.speculative import propose_draft, speculative_greedy_decode, verify_greedy


def test_draft_proposal_is_greedy_continuation_of_draft_model():
    config = ModelConfig(n_layers=1)
    weights = init_weights(config, seed=3, std=0.2)
    assert propose_draft([1, 2, 3], weights, config, 4) == greedy_decode([1, 2, 3], weights, config, 4)
    assert propose_draft([7], weights, config, 0) == []


def test_speculative_greedy_matches_target_greedy_decode():
    config = ModelConfig(n_layers=1)
    target = init_weights(config, seed=3, std=0.2)
    draft = init_weights(config, seed=5, std=0.2)
    expected = greedy_decode([1, 2, 3], target, config, 9)
    assert speculative_greedy_decode([1, 2, 3], target, config, draft, config, 9, 3) == expected
    assert speculative_greedy_decode([1, 2, 3], target, config, target, config, 9, 4) == expected
    assert verify_greedy([1, 2, 3], expected[:4], target, config) == expected[:5]
