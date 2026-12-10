import numpy as np

from infer.config import ModelConfig
from infer.generate import greedy_decode
from infer.model import forward, init_weights
from infer.ops import softmax
from infer.speculative import AcceptanceStats, propose_draft, residual_distribution, speculative_greedy_decode, speculative_sample_decode, verify_greedy, verify_rejection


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


def test_rejection_acceptance_keeps_target_mass_and_resamples_residual():
    rng = np.random.default_rng(0)
    same = np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3], [0.2, 0.2, 0.6]])
    assert verify_rejection([0, 1], same[:2], same, rng)[:2] == [0, 1]
    draft = np.array([[0.0, 1.0, 0.0]])
    target = np.array([[0.7, 0.0, 0.3], [1.0, 0.0, 0.0]])
    assert np.allclose(residual_distribution(target[0], draft[0]), [0.7, 0.0, 0.3])
    assert all(verify_rejection([1], draft, target, rng)[0] != 1 for _ in range(50))
    assert verify_rejection([0], np.array([[0.5, 0.5, 0.0]]), np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), rng) == [0, 2]


def chi_square(counts, probs):
    expected = probs * counts.sum()
    return float(((counts - expected) ** 2 / expected).sum())


def test_speculative_sampling_matches_target_distribution():
    config = ModelConfig(vocab_size=8, n_layers=1)
    target = init_weights(config, seed=3, std=0.5)
    draft = init_weights(config, seed=5, std=0.5)
    target_probs = softmax(forward(np.array([1, 2, 3]), target, config)[-1].astype(np.float64))
    draft_probs = softmax(forward(np.array([1, 2, 3]), draft, config)[-1].astype(np.float64))
    rng = np.random.default_rng(0)
    samples = [speculative_sample_decode([1, 2, 3], target, config, draft, config, 1, 2, rng)[0] for _ in range(2000)]
    counts = np.bincount(samples, minlength=8)
    assert chi_square(counts, target_probs) < 24.32
    assert chi_square(counts, draft_probs) > 24.32


def test_acceptance_stats_track_rate_and_tokens_per_step():
    config = ModelConfig(n_layers=1)
    target = init_weights(config, seed=3, std=0.2)
    draft = init_weights(config, seed=5, std=0.2)
    same = AcceptanceStats()
    speculative_greedy_decode([1, 2, 3], target, config, target, config, 10, 4, stats=same)
    assert same.acceptance_rate == 1.0 and same.tokens_per_step == 5.0 and same.steps == 2
    mixed = AcceptanceStats()
    speculative_greedy_decode([1, 2, 3], target, config, draft, config, 10, 3, stats=mixed)
    assert 0.0 <= mixed.acceptance_rate <= 1.0
    assert mixed.accepted + mixed.steps >= 10 and mixed.proposed == 3 * mixed.steps
    assert AcceptanceStats().tokens_per_step == 0.0
