"""The single-message retrieval measurement shared by the fast and large sweeps."""


def evaluate_masks(pair, k, message, candidates, embed_a, embed_b, record, *, levels, trials):
    import numpy as np

    record.parameters.update(corruption=levels, trials=trials)
    scores = {"residual": pair.procrustes_residual}
    for fraction in levels:
        successes = 0
        count = int(k * fraction)
        for trial in range(trials):
            vector = pair.encode_a_to_b(message, embed_a)
            if len(vector) != k:
                raise ValueError(f"Requested k={k}, received {len(vector)} coordinates")
            if count:
                np.random.seed(record.seed(trial))
                indices = np.random.choice(k, count, replace=False)
                vector[indices] = 0.0
            match, _ = pair.decode_at_b(vector, candidates, embed_b)
            if match == message:
                successes += 1
        scores[f"{int(fraction * 100)}%"] = successes / trials
    return scores
