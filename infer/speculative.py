import numpy as np

from infer.model import forward


def propose_draft(tokens, draft_weights, draft_config, k):
    proposal = list(tokens)
    for _ in range(k):
        proposal.append(int(np.argmax(forward(np.array(proposal), draft_weights, draft_config)[-1])))
    return proposal[len(tokens) :]
