import numpy as np

from infer.model import forward, init_kv_cache


def greedy_decode(prompt, weights, config, max_new_tokens, stop_tokens=(), use_cache=False):
    if len(prompt) + max_new_tokens > config.max_positions:
        raise ValueError("prompt plus new tokens exceeds max_positions")
    tokens = list(prompt)
    cache = init_kv_cache(config) if use_cache else None
    cached_len = 0
    for _ in range(max_new_tokens):
        logits = forward(np.array(tokens[cached_len:]), weights, config, cache, cached_len)
        cached_len = len(tokens) if use_cache else 0
        tokens.append(int(np.argmax(logits[-1])))
        if tokens[-1] in stop_tokens:
            break
    return tokens[len(prompt) :]
