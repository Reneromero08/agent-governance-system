"""Use only anonymous bits to extend a graph or stop a calibration.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B sweep.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
import learner


def collect(read, budget):
    """Receive the reference comparison, then one row per advance."""
    first = read()
    if not first:
        raise ValueError("Empty panel")
    pending = set(range(len(first)))
    history = [first]
    for _ in range(budget):
        row = read()
        if len(row) != len(first):
            raise ValueError("Panel size changed")
        history.append(row)
        pending = {i for i in pending if row[i] != first[i]}
        if not pending:
            return tuple(history)
    return None


def closure(model):
    """Every path must respect the incoming truth value at each vertex."""
    if model is None:
        return None
    links = set()
    effects = {}
    for i in learner.indices(model.kept):
        replies = []
        for bit in (0, 1):
            known = values = 0
            pending = [(i, bit)]
            while pending:
                j, answer = pending.pop()
                mask, ones = model.effects[j][answer]
                if (ones ^ values) & mask & known:
                    return None
                pending.extend((k, (ones >> k) & 1) for k in learner.indices(mask & ~known))
                known |= mask
                values |= ones
            replies.append((known, values))
            links.update((i, k) for k in learner.indices(known) if i < k)
        effects[i] = tuple(replies)
    return model._replace(effects=effects, related=tuple(sorted(links)))
