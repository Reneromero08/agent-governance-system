"""Choose a low-cost remedy from anonymous readings and a public parity law.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B benchmark.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a new measurement only when the transcript requires one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: model-based finite solver
"""
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Decision:
    diagnosis: str
    action: str
    channel: int | None
    cost: int
    viable: tuple


def differs(change, mask):
    return (change & mask).bit_count() % 2


def decide(ports, start, menu, display, read, budget, fault_limit=1, ranked=True):
    """read(-1) reopens ordered readings. Other handles buy one channel.

    A candidate is the XOR difference between two distinct preparations.
    Its counter records the fewest silent failures needed to explain the
    readings. A false positive is impossible under the stated sensor law.
    """
    if display[0] != display[1]:
        return Decision("distinct", "display", None, 0, ())
    initial = read(-1)
    if initial[0] != initial[1]:
        return Decision("procedural", "reinterpret", -1, 0, ())

    viable = {d: 0 for d in range(1, 1 << ports) if all(not differs(d, m) for m in start)}
    ordinary = [(1 << i) | (1 << j) for i, j in combinations(range(ports), 2)]
    moves = [i for i, m in enumerate(menu) if m.bit_count() == 2]
    cost = 0
    while viable:
        # Certify against the whole noiseless ordinary family, even if
        # the remaining budget permits only a subset of its actions.
        if all(not differs(d, m) for d in viable for m in ordinary):
            for i, m in enumerate(menu):
                if m.bit_count() == 1 and all(differs(d, m) for d in viable):
                    if cost+4 > budget:
                        return Decision("structural", "abstain", None, cost, tuple(viable))
                    a, b = read(i)
                    if a == b:
                        return Decision("unresolved", "abstain", None, cost+4, tuple(viable))
                    return Decision("structural", "intervene", i, cost+4, tuple(viable))
            return Decision("structural", "abstain", None, cost, tuple(viable))
        if cost >= budget or not moves:
            break
        score = {i: sum(differs(d, menu[i]) for d in viable) for i in moves}
        if not any(score.values()):
            break
        i = max(moves, key=score.get) if ranked else moves[0]
        moves.remove(i)
        a, b = read(i)
        cost += 1
        if a != b:
            witnesses = tuple(d for d in viable if differs(d, menu[i]))
            if witnesses:
                return Decision("sampling", "observe", i, cost, witnesses)
            break
        viable = {d: misses+differs(d, menu[i]) for d, misses in viable.items()
                  if misses+differs(d, menu[i]) <= fault_limit}
    return Decision("unresolved", "abstain", None, cost, tuple(viable))
