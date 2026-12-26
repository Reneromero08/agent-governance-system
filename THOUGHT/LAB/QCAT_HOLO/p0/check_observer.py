"""Independent P0.3 audit. The implementation never imports this module."""

from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

if __package__:
    from . import observer as o, check_geometry as ev
else:
    import observer as o
    import check_geometry as ev

g = ev.g
HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
RECEIPT = HERE / "observer_receipt.json"
REQUESTS = (o.LOW, o.CELL, o.BOTH)


def sources():
    files = [HERE / name for name in ("OBSERVER_PLAN.md", "geometry.py", "history.py",
                                      "observer.py", "check_geometry.py", "check_observer.py")]
    files += [ev.HARNESS, o.COMPASS / "compass_policy.py", o.COMPASS / "compass_world.py",
              o.COMPASS.parent / "birth_of_a_distinction/world.py", LAB / "_lib/formula.py"]
    assert ev.digest(files[0]) == "4433bab0775e6996aa9803d54d8006135f0b3395b5dd2bf66ef7af1b129fd1b0"
    assert ev.digest(files[1]) == "90397b614d87598f02c57fa7644651afbd4c0780fc912307f7cf0eea2fc0a1ad"
    assert ev.digest(files[2]) == "40e44a5c285a51541d87426eca627f45a1cc945f2d28ac0d2b813282ba7bb84a"
    assert ev.digest(files[-4]) == "9fe3f2976f6799fceb8764b9cb8ce6ef93a2a540f026325f071e1008ced13afa"
    return {str(p.relative_to(LAB)): ev.digest(p) for p in files}


def invariant(rows, pr, question):
    """Check every old state and read against the emitted code, without refinement."""
    if (pr.classes[0] or len(pr.classes) * 4 != len(rows)
            or set(pr.classes) != set(range(pr.program.states))):
        return False
    if question & o.CELL and not (pr.lanes & 1 or pr.frozen):
        return False
    for i, (q, write, move, turn) in enumerate(rows):
        old, read = divmod(i, 4)
        if pr.frozen and write % 2 != read % 2:
            return False
        if question & o.LOW and pr.decode[pr.classes[old]] != old % 2:
            return False
        # Insert arbitrary dummy values on discarded lanes.
        for fake in range(4):
            if (read ^ fake) & pr.lanes:
                continue
            j = 8 * pr.classes[old] + 2 * fake
            if pr.program.code[j] != pr.classes[q]:
                return False
            for k, field in enumerate((write, move, turn)):
                if pr.program.code[j + 1] // 4**k % 4 != field & pr.lanes:
                    return False
    return True


def completions(tape, head, lane):
    """Brute force all tapes consistent with the two intervals and the untouched cells."""
    stop = head + int(lane.pending == -1)
    start = head + int(lane.pending != 1)
    left = range(stop - lane.left, stop)
    right = range(start, start + lane.right)
    assert set(left) | set(right) <= set(range(len(tape)))
    for bits in product((0, 1), repeat=len(tape)):
        if sum(bits[i] for i in left) != lane.left_ones:
            continue
        if sum(bits[i] for i in right) != lane.right_ones:
            continue
        if lane.pending >= 2 and bits[head] != lane.pending - 2:
            continue
        if all(bits[i] == v or i in left or i in right or (i == head and lane.pending >= 2)
               for i, v in enumerate(tape)):
            yield bits


def suffix(rows, l, r, state, n):
    """Run ordinary tapes from a specified boundary. No compiled entries or history law."""
    q, x, y, dx, dy, _ = state.control
    tape, pos, sign = [list(l), list(r)], [x, y], [dx, dy]
    word = l[0] * 4**n
    for j in range(n):
        read = tape[0][pos[0]] + 2 * tape[1][pos[1]]
        word += read * 4**j
        q, write, move, turn = rows[4 * q + read]
        for k in (0, 1):
            tape[k][pos[k]] = write // 2**k % 2
            if turn & (1 << k) and (state.clock + j) % max(2, len(l) // 2) == k:
                sign[k] *= -1
            if move & (1 << k):
                if pos[k] + sign[k] not in range(len(l)):
                    sign[k] *= -1
                if len(l) > 1:
                    pos[k] += sign[k]
    return word, (q % 2, tape[0][0], l[x])


def brute(rows, l, r, state, n, counts):
    expected = {}
    for a, b in product(completions(l, state.control.x, state.a),
                        completions(r, state.control.y, state.b)):
        word, values = suffix(rows, a, b, state, n)
        assert expected.setdefault(word, values) == values
        counts["ordered_completions"] += 1
    return expected


def filter_bits(v, request):
    return tuple(x for k, x in enumerate(v) if request // 2**k % 2)


def groups(table, request, subset):
    bins = defaultdict(list)
    for word, values in table.items():
        bins[word & subset].append(filter_bits(values, request))
    return {key: tuple(min(col) if min(col) == max(col) else None for col in zip(*series))
            for key, series in bins.items()}


def check_menu(table, n, request, permit, counts):
    work = Counter()
    plan = o.compile_menu(table, n, request, work, permit)
    assert plan.mask & ~permit == 0
    assert plan.verdicts == groups(table, request, plan.mask)
    assert plan.complete == all(None not in v for v in plan.verdicts.values())
    if not plan.complete:
        assert plan.mask == permit
        counts["ambiguous_menus"] += 1
    else:
        # Independent lower bound. Find an ambiguous projection for each smaller set.
        for subset in range(permit + 1):
            if subset & ~permit or subset.bit_count() >= plan.mask.bit_count():
                continue
            assert any(None in v for v in groups(table, request, subset).values())
            counts["smaller_sets_refuted"] += 1
    counts["menus"] += 1
    return plan


def audit(p, rows, l, r, steps, totals, *, exhaustive=False, core=None):
    path = list(ev.physical(rows, l, r, steps))
    final = path.pop()
    if core:
        assert final == core.oracle_coupled_2tape_nonoblivious(l, r, steps)
    answer = (final[0] % 2, final[1][0])
    totals["cases"] += 1
    probes, costs = [], []
    if steps:
        run = o.prefix(p, l, r, steps)
        state, checker = run.state, run.checker
        n = steps - state.clock
        before = list(ev.physical(rows, l, r, state.clock))[-1]
        assert state.control == (path[-n - 1].after if state.clock else
                                 g.Control(0, 0, len(l) - 1, 1, -1, 0))
        key, values = suffix(rows, before[1], before[2], state, n)
        assert values[:2] == answer
        table = o.alternatives(run.law, state, Counter())
        assert table[key] == values
        if exhaustive:
            assert table == brute(rows, l, r, state, n, totals)
        full = 2 * 4**n - 1
        totals["alternatives"] += len(table)
        totals["multiple"] += int(len(table) > 1)
        for request in REQUESTS:
            plan = check_menu(table, n, request, full, totals)
            assert plan.complete
            work = Counter()
            got = o.read_probes(checker, plan.mask, work)
            assert got == key & plan.mask
            assert plan.verdicts[got] == filter_bits(answer, request)
            probes.append(plan.mask.bit_count())
            costs.append(work["probe_row_reads"] + work["probe_local_reads"])
            if exhaustive:
                for permit in (0, 1, 4**n):
                    partial = check_menu(table, n, request, permit, totals)
                    tag = o.read_probes(checker, partial.mask, Counter())
                    assert tag == key & partial.mask
                    for x, y in zip(partial.verdicts[tag], filter_bits(answer, request)):
                        assert x is None or x == y
        assert o.read_probes(checker, full, Counter()) == key
        assert run.finish() == final
    # Public service recomputes the projection with no reference outputs or boundary.
    ledger = {}
    for request in REQUESTS:
        expected = filter_bits(answer, request)
        for direct, reduce in ((False, True), (True, True), (True, False)):
            value, cost = o.observe(p, l, r, steps, request, direct=direct, reduce=reduce)
            assert value == expected
            if len(l) == 64:
                name = ("projected_direct" if reduce else "direct") if direct else "compiler"
                ledger.setdefault(name, []).append(dict(cost))
            totals["public_answers"] += 1
    return dict(width=len(l), horizon=steps, answer=answer, probes=probes, accesses=costs,
                alternatives=len(table) if steps else 0, **({"ledger": ledger} if ledger else {}))


def projections(rows):
    p = g.Program.encode(rows)
    result = []
    for request in REQUESTS:
        work = Counter()
        pr = o.project(p, request, work)
        assert invariant(rows, pr, request)
        result.append(dict(lanes=pr.lanes, classes=pr.program.states, frozen=pr.frozen,
                           work=dict(work)))
    return result


def controls(counts):
    sweep = [(0, r, 1, 0) for r in range(4)]
    p = g.Program.encode(sweep)
    states, results = [], []
    for left in (bytes([1, 0, 0, 0]), bytes([0, 0, 1, 0]), bytes([0, 1, 0, 0])):
        right = bytes(4)
        audit(p, sweep, left, right, 7, counts, exhaustive=True)
        run = o.prefix(p, left, right, 7)
        states.append(run.state)
        table = o.alternatives(run.law, run.state, Counter())
        key = o.read_probes(run.checker, 127, Counter())
        results.append(table[key])
    assert len(set(states)) == 1 and len(table) == 3
    assert results == [(0, 1, 0), (0, 0, 1), (0, 0, 0)]
    menus = []
    for request, permit, complete, cost in ((1, 127, True, 0), (2, 127, True, 1),
                                             (2, 1, False, 1), (5, 127, True, 1),
                                             (5, 64, False, 1), (7, 127, True, 2)):
        plan = check_menu(table, 3, request, permit, counts)
        assert plan.complete == complete and plan.mask.bit_count() == cost
        menus.append(dict(request=request, permit=permit, mask=plan.mask, complete=complete))
    # Right read changes the hidden controller label. Neither output needs that label.
    single = [((q ^ r) & 1 | (r & 2), r ^ (q & 1), 1, 0)
              for q in range(4) for r in range(4)]
    one = g.Program.encode(single)
    pr = o.project(one, o.BOTH, Counter())
    assert pr.lanes == 1 and pr.program.states == 2
    assert not invariant(single, pr._replace(classes=bytes([0, 0, 1, 1])), o.BOTH)
    assert not invariant(single, pr._replace(lanes=0), o.LOW)
    for bits in product((0, 1), repeat=6):
        audit(one, single, bytes(bits[:3]), bytes(bits[3:]), 7, counts, exhaustive=True)
    # A forgotten lane can also be the only one that matters.
    right_only = [(r >> 1, r, 2, 0) for q in range(2) for r in range(4)]
    right = g.Program.encode(right_only)
    rp = o.project(right, o.BOTH, Counter())
    assert rp.lanes == 2 and rp.frozen
    audit(right, right_only, bytes([1, 0]), bytes([0, 1]), 6, counts, exhaustive=True)
    for bad in (-1, 128):
        try:
            o.compile_menu(table, 3, 1, Counter(), bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid menu")
    return dict(aliases=results, contracts=menus, sweep=projections(sweep),
                single=projections(single), right=projections(right_only))


def run():
    core = ev.load_core()
    record = dict(sources=sources())
    p = g.coupled_program()
    rows = [ev.raw_s5(core, q, k % 2, k // 2) for q in range(120) for k in range(4)]
    assert p == g.Program.encode(rows)
    record["coupled_projection"] = projections(rows)
    tiny = Counter()
    for w in (1, 2, 3):
        for data in product((0, 1), repeat=2 * w):
            for steps in (0, 4, 5, 6, 7, 8):
                audit(p, rows, bytes(data[:w]), bytes(data[w:]), steps, tiny,
                      exhaustive=True, core=core)
    record["tiny"] = dict(tiny)
    control = Counter()
    record["controls"] = controls(control)
    record["control_checks"] = dict(control)
    large, wall, held = Counter(), [], []
    rng = Random(20261209)
    for w in (8, 16, 32, 64):
        for _ in range(2):
            data = bytes(rng.randint(0, 1) for _ in range(2 * w))
            wall.append(audit(p, rows, data[:w], data[w:], w * w, large, core=core))
    rng = Random(26122203)
    for seed, size in ((26122201, 13), (26122202, 29)):
        data = ev.fresh(seed, size)
        held.append(dict(seed=seed, projections=projections(data), cases=[]))
        for w in (5, 11, 25, 51):
            for _ in range(2):
                bits = bytes(rng.randrange(2) for _ in range(2 * w))
                case = audit(g.Program.encode(data), data, bits[:w], bits[w:], w*w + 3, large)
                held[-1]["cases"].append(case)
    record.update(large=dict(large), wall=wall, holdouts=held)
    return json.loads(json.dumps(record))


if __name__ == "__main__":
    if sys.argv[1:] not in (["--check"], ["--record"], ["--show"]):
        raise SystemExit("use --check, --record or --show")
    result = run()
    if sys.argv[1] == "--record":
        with RECEIPT.open("x") as out:
            out.write(json.dumps(result, sort_keys=True, indent=2) + "\n")
    elif sys.argv[1] == "--check":
        assert result == json.loads(RECEIPT.read_bytes())
    else:
        print(json.dumps(result, sort_keys=True, indent=2))
    print({k: result[k] for k in ("tiny", "control_checks", "large")})
