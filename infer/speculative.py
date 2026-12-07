import numpy as np

from infer.model import forward


def propose_draft(tokens, draft_weights, draft_config, k):
    proposal = list(tokens)
    for _ in range(k):
        proposal.append(int(np.argmax(forward(np.array(proposal), draft_weights, draft_config)[-1])))
    return proposal[len(tokens) :]


def verify_greedy(tokens, proposal, target_weights, target_config):
    logits = forward(np.array(list(tokens) + list(proposal)), target_weights, target_config)
    target_choices = [int(t) for t in np.argmax(logits[len(tokens) - 1 :], axis=-1)]
    accepted = []
    for drafted, chosen in zip(proposal, target_choices):
        if drafted != chosen:
            break
        accepted.append(drafted)
    return accepted + [target_choices[len(accepted)]]


def speculative_greedy_decode(prompt, target_weights, target_config, draft_weights, draft_config, max_new_tokens, k):
    tokens = list(prompt)
    while len(tokens) - len(prompt) < max_new_tokens:
        proposal = propose_draft(tokens, draft_weights, draft_config, k)
        tokens.extend(verify_greedy(tokens, proposal, target_weights, target_config))
    return tokens[len(prompt) : len(prompt) + max_new_tokens]
