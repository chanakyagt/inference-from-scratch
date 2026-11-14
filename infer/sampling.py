import numpy as np

from infer.ops import softmax


def top_k_filter(logits, k):
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    kth = np.partition(logits, -k)[-k]
    return np.where(logits < kth, -np.inf, logits)


def top_p_filter(logits, p):
    if p >= 1.0:
        return logits
    order = np.argsort(-logits, kind="stable")
    cumulative = np.cumsum(softmax(logits.astype(np.float64))[order])
    keep_count = int(np.searchsorted(cumulative, p)) + 1
    filtered = np.full_like(logits, -np.inf)
    filtered[order[:keep_count]] = logits[order[:keep_count]]
    return filtered


def min_p_filter(logits, min_p):
    if min_p <= 0.0:
        return logits
    probs = softmax(logits.astype(np.float64))
    return np.where(probs < min_p * probs.max(), -np.inf, logits)


def sample_token(logits, rng, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):
    if temperature == 0:
        return int(np.argmax(logits))
    scaled = logits.astype(np.float64) / temperature
    probs = softmax(min_p_filter(top_p_filter(top_k_filter(scaled, top_k), top_p), min_p))
    return int(rng.choice(len(probs), p=probs))


def apply_penalties(logits, previous_tokens, repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0):
    counts = np.bincount(np.asarray(previous_tokens, dtype=np.int64), minlength=logits.shape[-1])
    seen = counts > 0
    penalized = logits.astype(np.float64)
    penalized = np.where(seen & (penalized > 0), penalized / repetition_penalty, penalized)
    penalized = np.where(seen & (penalized <= 0), penalized * repetition_penalty, penalized)
    return penalized - frequency_penalty * counts - presence_penalty * seen
