"""Induce a fee and site comparison. Implementation by DeepSeek Flash via OpenCode Go.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
def _isint(x):
    return isinstance(x, int) and not isinstance(x, bool)


def vote(arm, site):
    if not _isint(arm) or arm not in (16, 17): raise ValueError("arm must be 16 or 17")
    if not _isint(site) or not 0 <= site <= 4: raise ValueError("site must be in 0..4")
    return (2 * arm - 33) * (0, 1, 1, -1, 0)[site]


def _erases(program, site, fee):
    ps, op, th = program
    if op == 0 or site != ps: return False
    if op == 1: return fee == th
    if op == 2: return fee <= th
    return fee >= th


def _check_program(program):
    if not isinstance(program, tuple) or len(program) != 3: raise ValueError("program must be a 3-tuple")
    if not all(_isint(v) for v in program): raise ValueError("program entries must be ints")
    if any(not 0 <= v <= 255 for v in program): raise ValueError("program entries must be bytes")
    ps, op, th = program
    if op == 0:
        if ps != 0 or th != 0: raise ValueError("no-erase must be (0, 0, 0)")
    elif op not in (1, 2, 3): raise ValueError("bad operator")
    elif ps > 4: raise ValueError("program site must be in 0..4")


def fit(rows):
    """Learn which local reading to erase on paid pairs from the same row."""
    try: iterator = iter(rows)
    except TypeError: raise ValueError("rows must be iterable") from None
    seen = set()
    groups = {}
    for row in iterator:
        if isinstance(row, (str, bytes, bytearray)): raise ValueError("bad row")
        try: device, bag, ordinal, arm, site, fee = row
        except (TypeError, ValueError): raise ValueError("row must have 6 entries") from None
        values = (device, bag, ordinal, arm, site, fee)
        if not all(_isint(v) for v in values): raise ValueError("row entries must be ints")
        if arm not in (16, 17): raise ValueError("bad arm")
        if not 0 <= site <= 4: raise ValueError("bad site")
        if fee < 0: raise ValueError("bad fee")
        full_key = (device, bag, ordinal, arm)
        if full_key in seen: raise ValueError("duplicate row key")
        seen.add(full_key)
        groups.setdefault((device, bag, ordinal), {})[arm] = (site, fee)
    paired_rows = singles = contradictions = 0
    labels = []
    for arms in groups.values():
        if len(arms) == 1:
            singles += 1
            continue
        paired_rows += 2
        (s16, f16), (s17, f17) = arms[16], arms[17]
        v16, v17 = vote(16, s16), vote(17, s17)
        bad = v16 != 0 and v17 != 0 and v16 == -v17
        if bad: contradictions += 1
        if v16 != 0: labels.append((s16, f16, 1 if bad else 0))
        if v17 != 0: labels.append((s17, f17, 1 if bad else 0))
    observed = {(s, f) for s, f, _ in labels if f <= 255}
    candidates = [(0, 0, 0)]
    for s, f in sorted(observed):
        for op in (1, 2, 3):
            candidates.append((s, op, f))
    comparisons = 0
    best_key = None
    best = None
    best_stats = None
    for program in candidates:
        errors = missed = 0
        for s, f, target in labels:
            comparisons += 1
            predicted = 1 if _erases(program, s, f) else 0
            if predicted != target:
                if target: missed += 1
                else: errors += 1
        key = (errors + missed, errors, program)
        if best_key is None or key < best_key:
            best_key = key
            best = program
            best_stats = (errors + missed, errors, missed)
    mistakes, errors, missed = best_stats
    stats = {
        "paired_rows": paired_rows,
        "singles": singles,
        "contradictions": contradictions,
        "labels": len(labels),
        "candidates": len(candidates),
        "comparisons": comparisons,
        "mistakes": mistakes,
        "erroneously_erased": errors,
        "missed_bad": missed,
    }
    return best, stats


def clean(program, arm, site, fee):
    _check_program(program)
    v = vote(arm, site)
    if not _isint(fee) or fee < 0: raise ValueError("fee must be nonnegative int")
    return 0 if _erases(program, site, fee) else v
