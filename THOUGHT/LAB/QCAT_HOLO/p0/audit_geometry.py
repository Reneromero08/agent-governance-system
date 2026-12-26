"""Check the open labels and recount the crossing edges outside the compiler."""

from collections import Counter
from itertools import product
import json

if __package__:
    from . import check_geometry as ev, geometry as g
else:
    import check_geometry as ev
    import geometry as g


def all_labels(p, rows, width):
    """Exercise all 256 open coordinates before binding a single input."""
    before = g.Control(0, 0, width - 1, 1, -1, 0)
    counts = Counter()
    for label in range(256):
        block = g.open_entry(p, width, 0, 4, before, label)
        counts[block.events] += 1
    # Enumerate physical inputs independently. A trace with k first reads
    # leaves 2w-k unused input bits and 8-k unused branch bits.
    visited = set()
    for data in product((0, 1), repeat=2 * width):
        trace = ev.physical(rows, data[:width], data[width:], 4)
        events = []
        k = 0
        for _ in range(4):
            e = next(trace)
            k += e[:2].count(g.INITIAL)
            events.append(g.Event(*(g.EXTERNAL if x == g.INITIAL else x for x in e[:2]), *e[2:]))
        assert counts[tuple(events)] == 1 << (8 - k)
        visited.add(tuple(events))
    assert visited == counts.keys()
    return len(visited)


def recount(core, rows, receipt):
    # Generate the published harness cases in its own order. Only inspect
    # the evaluator's event stream, never a compiled port or saved trajectory.
    rng = ev.Random(20261209)
    for w in (8, 16, 32, 64):
        per_input = []
        for _ in range(2):
            l, r = (tuple(rng.randint(0, 1) for _ in range(w)) for _ in range(2))
            trace = ev.physical(rows, l, r, w * w)
            c = 0
            for t in range(w * w):
                c += sum(0 <= source < t - t % 4 for source in next(trace)[:2])
            assert next(trace) == core.oracle_coupled_2tape_nonoblivious(l, r, w * w)
            per_input.append(c)
        assert sum(per_input) == receipt["arm_counts"][f"core{w}"]["cross_block_edges"]
        print(f"width {w}: inter-block reads {per_input}")


def main():
    core = ev.load_core()
    receipt = json.loads(ev.RECEIPT.read_bytes())
    p = g.coupled_program()
    rows = [ev.raw_s5(core, q, k % 2, k // 2) for q in range(120) for k in range(4)]
    for w in (1, 2, 3):
        print(f"width {w}: 256 branch labels cover {all_labels(p, rows, w)} open histories")
    recount(core, rows, receipt)


if __name__ == "__main__":
    main()
