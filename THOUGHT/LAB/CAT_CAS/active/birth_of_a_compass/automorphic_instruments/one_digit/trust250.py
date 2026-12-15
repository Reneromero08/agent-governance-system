"""Separate an observed contradiction, a scoped guarantee and an unresolved case.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_250
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""

from proof250 import check


def challenge(reader, read, demand="isolated", focus=None):
    """Run the frozen policy, then audit only bits the observer paid for.

    Default to a possible fault on any one row, button and pattern.
    An edge promise or restriction of the challenged locations must be explicit.
    Never label a compatible unverified completion as an established rule.
    """
    if demand not in ("edge", "isolated"):
        raise ValueError("Unknown persistence assumption")
    locations = {(i, a) for i in reader.rows for a in (1, 2, 4)}
    if focus is not None:
        if not focus or not set(focus) <= locations:
            raise ValueError("Invalid location scope")
        locations = set(focus)
    paid = {}

    def log(i, a, masks):
        before, raw = paid.get((i, a), (0, 0))
        result = read(i, a, masks)
        paid[i, a] = before | masks, raw | result
        return result

    out = reader.run(log)
    scope = dict(calls=out["calls"], demand=demand, locations=len(locations))
    audit = check(reader.rows, paid)
    if not audit["compatible"]:
        return dict(**scope, verdict="reject", evidence=audit["witness"])
    if out["status"] == "reject":
        raise ValueError("Duplicate disagreement unexpectedly compatible")

    def hidden_run(mask):
        # Find one possible unseen deviation. Position h-1 represents h.
        if demand == "isolated":
            return mask & -mask
        for k in range(reader.n.bit_length()):
            d = 1 << k
            candidates = mask & (mask >> d)
            while candidates:
                lo = candidates & -candidates
                if not lo.bit_length() & d:
                    return lo | (lo << d)
                candidates ^= lo
        return 0

    # A stable completion plus an entirely unqueried flip has identical
    # replies on the whole transcript. Give both alternatives to the caller.
    for i, a in sorted(locations):
        missing = reader.full ^ paid.get((i, a), (0, 0))[0]
        extra = hidden_run(missing)
        if extra:
            return dict(**scope, verdict="unresolved", compatible=audit["example"],
                        hidden_flip=(i, a, extra))
    # A distinct measured twin must protect each possible fault. This test
    # is sufficient. Incomplete twin coverage does not imply impossibility.
    for i, a in sorted(locations):
        paired = 0
        for j, f in reader.rows.items():
            if j != i and f == reader.rows[i]:
                paired |= paid.get((j, a), (0, 0))[0]
        paired &= paid.get((i, a), (0, 0))[0]
        if hidden_run(reader.full ^ paired):
            return dict(**scope, verdict="unresolved", compatible=audit["example"])
    answer = dict(**scope, verdict="supported")
    if "law" in out:
        answer["law"] = out["law"]
    return answer
