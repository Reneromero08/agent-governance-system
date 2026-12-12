"""Implement any predicate on the seven divisibility levels using paid hits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 bound the binary communication needed to correct one bad observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
OFF-FRAME: calibration audit of systematic errors in composition
"""
from functools import lru_cache


@lru_cache(None)
def plan(code, lo, hi):
    """Minimize worst comparison pulses in this family after hit scans."""
    bits = {(code >> k) & 1 for k in range(lo, hi+1)}
    if len(bits) == 1:
        return 0, bits.pop()
    choices = []
    for cut in range(lo+1, hi+1):
        k = 1 << (6-cut)
        low, no = plan(code, lo, cut-1)
        high, yes = plan(code, cut, hi)
        length = 2 if k == 1 else 65+k
        choices.append((length + max(low, high), (k, no, yes)))
    return min(choices)


def report(code, orientation, ask):
    if not 0 < code < 127 or orientation not in (0, 1):
        raise ValueError("Unknown predicate or registration")
    # Adding 32 interchanges raw levels five and six only.
    if orientation and (code & 96) in (32, 64):
        code ^= 96
    _, node = plan(code, 0, 6)

    def hit(side):
        return next(i for i in range(64) if ask(side, (i,)))

    left, right = hit(0), hit(1)
    composed = None
    while not isinstance(node, int):
        k, no, yes = node
        word = (left, right)*k
        if k > 1:
            if composed is None:
                composed = hit(2)
            word += (composed,)*(65-k)
        node = yes if ask(2, word) else no
    return node
