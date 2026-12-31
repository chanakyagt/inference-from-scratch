from infer.config import ModelConfig
from infer.engine import Engine
from infer.generate import greedy_decode
from infer.model import init_weights


def test_engine_generate_matches_greedy_decode_per_prompt():
    config = ModelConfig()
    weights = init_weights(config, seed=8, std=0.2)
    engine = Engine(weights, config, n_blocks=6, block_size=4, max_batch_tokens=8, chunk_prefill=True)
    prompts = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [4, 4], [9, 1, 6]]
    outputs = engine.generate(prompts, max_new_tokens=4)
    assert outputs == [greedy_decode(prompt, weights, config, 4) for prompt in prompts]
    assert engine.scheduler.allocator.n_free == 6


def test_engine_records_ttft_tpot_and_throughput():
    config = ModelConfig()
    weights = init_weights(config, seed=8, std=0.2)
    ticks = iter(range(100))
    engine = Engine(weights, config, n_blocks=6, block_size=4, max_batch_tokens=4, chunk_prefill=True, clock=lambda: next(ticks))
    engine.generate([[1, 2, 3, 4, 5, 6], [7]], max_new_tokens=3)
    assert engine.metrics["ttft"] == [2, 2]
    assert engine.metrics["tpot"] == [1.0, 1.0]
    assert engine.metrics["throughput"] == 6 / 6


def test_engine_stream_yields_greedy_tokens_and_frees_blocks_when_closed_early():
    config = ModelConfig()
    weights = init_weights(config, seed=8, std=0.2)
    engine = Engine(weights, config, n_blocks=6, block_size=4, max_batch_tokens=4, chunk_prefill=True)
    prompt = [1, 2, 3, 4, 5, 6]
    expected = greedy_decode(prompt, weights, config, 4)
    stream = engine.stream(prompt, max_new_tokens=4)
    assert next(stream) == expected[0]
    assert engine.scheduler.allocator.n_free < 6
    stream.close()
    assert engine.scheduler.allocator.n_free == 6
    assert list(engine.stream(prompt, max_new_tokens=4)) == expected
    assert engine.scheduler.allocator.n_free == 6
