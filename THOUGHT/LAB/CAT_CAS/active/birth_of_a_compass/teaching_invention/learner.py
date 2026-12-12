"""An anonymous teacher, a short instruction language and matched recipients.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 teaching instrument discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from functools import cache
from math import comb


def calibrate(buttons, single):
    """Each role must have a unique observational signature."""
    roles = {}
    for button in buttons:
        clean, rows = single(button)
        signature = clean, any(len(row) > 1 for row in rows)
        if signature in roles:
            raise ValueError("Ambiguous buttons")
        roles[signature] = button
    return roles[False, False], roles[True, True], roles[True, False]


def program(p, roles, mask):
    advance, read, fill = roles
    if not 0 < mask < 1 << p or mask.bit_count() % 2:
        raise ValueError("Illegal mask")
    return tuple(b for j in range(p)
                 for b in (read if (mask >> j) & 1 else fill, advance))


def outcome(before, reply):
    clean, rows = reply
    if not clean:
        raise ValueError("Loan changed at sampling")
    if any(len(row) != 1 for row in rows):
        return "variable"
    after = tuple(next(iter(row)) for row in rows)
    if after == before:
        return "unchanged"
    if len(set(zip(before, after, strict=True))) == len(before):
        return "split"
    # A sealed device can change a reading without separating any antipodes.
    return "partial"


@cache
def expand(p, code):
    if not 0 <= code < 96:
        raise ValueError("Invalid instruction")
    lag, table = 1 + code//32, (code//2) % 16
    marks = 1
    sequence = []
    for _ in range(p-1):
        nxt = 0
        for i in range(p):
            index = 2*((marks >> i) & 1) + ((marks >> ((i-lag) % p)) & 1)
            nxt |= ((table >> index) & 1) << i
        if not nxt or nxt.bit_count() % 2:
            return ()
        sequence.append(nxt)
        marks = nxt
    return tuple(sequence)


def search(p, probe, masks, later, pilot=False):
    """Only test programs in the list. Stop on an unsupported outcome."""
    budget = p.bit_length()-1
    lo, hi = 0, len(masks)
    if not masks:
        return None
    if pilot:
        response = probe(masks[0])
        budget -= 1
        if response == "split":
            return masks[0]
        if response == "partial":
            return None
        lo, later = 1, response == "variable"
    while lo < hi and budget:
        j = (lo+hi)//2
        response = probe(masks[j])
        budget -= 1
        if response == "split":
            return masks[j]
        if response == "partial":
            return None
        if (response == "variable") == bool(later):
            lo = j+1
        else:
            hi = j
    return None


def teach(p, observations):
    scores = {}
    for code in range(96):
        masks = expand(p, code)
        scores[code] = sum(search(p, table.__getitem__, masks, code & 1) is not None
                           for table in observations)
    return max(scores, key=scores.get), scores


@cache
def independent(p):
    """Maximize legal variety without any training examples."""
    variety = {code: len(set(expand(p, code))) for code in range(0, 96, 2)}
    return tuple(code for code, size in variety.items() if size == max(variety.values()))


@cache
def algebra(p):
    return tuple(sum((comb(j, i) % 2) << i for i in range(j+1))
                 for j in range(1, p))


def legacy(p, probe):
    length = p
    while length > 1:
        mask = (1 << length)-1
        if probe(mask) == "split":
            return mask
        length //= 2
    return None


def policies(p, message):
    """Every yielded strategy is run in isolation with its own query log."""
    yield "taught", lambda probe: search(p, probe, expand(p, message), message & 1)
    yield "flipped", lambda probe: search(p, probe, expand(p, message), 1-(message & 1))
    yield "legacy", lambda probe: legacy(p, probe)
    yield "algebra", lambda probe: search(p, probe, algebra(p), True)
    for code in independent(p):
        for direction in (0, 1):
            yield "untaught", lambda probe, c=code, d=direction: search(p, probe, expand(p, c), d)
        yield "active", lambda probe, c=code: search(p, probe, expand(p, c), None, pilot=True)
