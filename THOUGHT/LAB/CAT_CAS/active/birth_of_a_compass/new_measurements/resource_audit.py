#!/usr/bin/env python3
"""Independent small-world checks on the inference and depletion interfaces.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -W error resource_audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish shared influence from absolute capacity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic observers and priced interventions, no hardware claim
Research-Gate: diagnostic retrospective replay only, no optimization
"""

import invent as I
import resource_live as live


def partitions(labels=(0,)):
    """Restricted growth strings enumerate unlabeled partitions once."""
    if len(labels) == 8:
        yield labels
        return
    for label in range(max(labels) + 2):
        yield from partitions((*labels, label))


def probe(labels, m, seed):
    # Replace the entire rig with an arithmetic oracle. A snapshot
    # costs a multiple of m per member once the width is usable.
    pools = [{j for j in range(8) if labels[j] == x} for x in labels]
    debits = [0] * 8

    def spend(j, n, kind):
        debits[j] += n

    def balances():
        return [
            seed + 19 * i - sum(debits[j] for j in group)
            for i, group in enumerate(pools)
        ]

    # Keep one starting amount per pool, shared by every member.
    def residues():
        b = balances()
        return [b[min(group)] % m for group in pools]

    def snap(width):
        if width != m:
            return [I.DARK] * 8
        return [I.MATCH if r == 0 else I.DIFFER for r in residues()]

    width, links, end, errors = live.infer(snap, spend, seed)
    assert width == m and links == pools and end == residues() and errors == 0


def boundary(labels):
    """Independent job oracle. The direct method needs a positive balance at first contact."""
    left = [17 + j * 11 for j in range(1 + max(labels))]
    initial = left.copy()
    posted = [0] * 8

    def request(j, n):
        if left[labels[j]] < n:
            return False
        left[labels[j]] -= n
        posted[j] += n
        return True

    inferred = live.reconstruct(None, request, posted, 1)
    assert len(inferred) == len(initial) and not any(left)
    for group, total in inferred:
        p = labels[min(group)]
        assert group == {i for i in range(8) if labels[i] == p}
        assert total == initial[p]


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    count = 0
    for count, labels in enumerate(partitions(), 1):
        for m in (2, 3, 7, 11):
            probe(labels, m, 10000 + count)
        boundary(labels)
    assert count == 4140
    # Boundary counterexample. Empty independent supplies all decline,
    # exactly like a single empty supply.
    assert live.reconstruct(None, lambda j, n: False, [0] * 8, 1) == [
        (set(range(8)), 0)
    ]
    print(
        "PASS 4140 partitions, 16560 residue tests, 4140 direct drains and empty-pool counterexample"
    )


if __name__ == "__main__":
    main()
