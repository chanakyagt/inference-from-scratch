from infer.config import ModelConfig
from infer.generate import greedy_decode
from infer.model import init_weights
from infer.speculative import propose_draft


def test_draft_proposal_is_greedy_continuation_of_draft_model():
    config = ModelConfig(n_layers=1)
    weights = init_weights(config, seed=3, std=0.2)
    assert propose_draft([1, 2, 3], weights, config, 4) == greedy_decode([1, 2, 3], weights, config, 4)
    assert propose_draft([7], weights, config, 0) == []
