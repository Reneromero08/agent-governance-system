"""Audit proposal normalization, exact scores and the dense verifier separately."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path
from random import Random
import sys

if __package__:
    from . import check_geometry as ev, geometry as g, history as h
else:
    import check_geometry as ev
    import geometry as g
    import history as h


HERE = Path(__file__).resolve().parent
PLAN = HERE / "HISTORY_PLAN.md"
RECEIPT = HERE / "history_receipt.json"


def sweep():
    # Identity write on both tapes. Only the left head moves.
    rows = [(0, read, 1, 0) for read in range(4)]
    return g.Program.encode(rows), rows


def exhaustive(p, l, r, T, expected):
    """Traverse the full proposal tree, including every invalid suffix."""
    law = h.Law(p, l, r, T)
    total, valid, leaves, survivors = Fraction(0), Fraction(0), 0, 0

    def walk(state, path, mass):
        nonlocal total, valid, leaves, survivors
        if state.clock == T:
            total += mass
            leaves += 1
            if tuple(path) == expected:
                valid += mass
                survivors += 1
            return
        outgoing = Fraction(0)
        for candidate in law.offers(state):
            assert 0 < candidate.probability <= 1
            outgoing += candidate.probability
            walk(candidate.state, path + (candidate.block,), mass * candidate.probability)
        assert outgoing == 1

    walk(law.initial(), (), Fraction(1))
    assert total == 1 and valid > 0 and survivors == 1
    return valid, leaves


def independent(rows, l, r, T):
    """Deliberately expensive audit. Use actual addresses and ordered memory.

    There is no Lane, transition bytecode, open-entry call or checker here.
    An external arrival from the left can only draw from previously touched
    addresses >= its current position, and conversely for the other direction.
    """
    physical = ev.physical(rows, l, r, T)
    visited = [{}, {}]
    previous = [None, None]
    control = g.Control(0, 0, len(l) - 1, 1, -1, 0)
    for start in range(0, T, 4):
        before, weight, events, k = control, Fraction(1), [], 0
        for t in range(start, min(T, start + 4)):
            event = next(physical)
            links = list(event[:2])
            for lane, pos in enumerate((control.x, control.y)):
                tape = visited[lane]
                if links[lane] < start:
                    k += 1
                    links[lane] = g.EXTERNAL
                    if pos in tape and pos != previous[lane]:
                        step = pos - previous[lane]
                        candidates = [v for a, v in tape.items() if (a - pos) * step >= 0]
                        weight *= Fraction(candidates.count(tape[pos]), len(candidates))
                tape[pos] = (event.write >> lane) & 1
                previous[lane] = pos
            control = event.after
            events.append(g.Event(*links, *event[2:]))
        yield g.Block(start, before, tuple(events), k), weight
    yield next(physical)


def measure(p):
    # Integer bounds on -log2(p), including exact powers of two.
    n, d = p.numerator, p.denominator
    assert 0 < n <= d
    low = (d // n).bit_length() - 1
    high = ((d - 1) // n).bit_length()
    assert n << low <= d <= n << high
    return dict(b_floor=low, b_ceil=high, numerator_bits=n.bit_length(),
                denominator_bits=d.bit_length(),
                exact_sha256=sha256(f"{n:x}/{d:x}".encode()).hexdigest())


def capacity(w, T, work, mass_temp=0):
    """Declared logical slots. Python object and stack overhead is measured separately."""
    layout = ev.wire_budget(w, T)
    a = w.bit_length()
    # Four bags each with population and ones. Two arrival modes per tape
    # plus the two stationary symbols. The law also carries a clock.
    state = 8 * a + 4 + layout["control_bits"] + max(1, T.bit_length())
    # One local weight is a product of at most eight fractions <= w/w.
    # Reserve a block, control, side choices, labels, product and scratch
    # in each visit. There are at most 5 levels plus one retained winner.
    frac = 2 * (8 * a + 1)
    frame = layout["block_bits"] + 4 * state + 8 * frac + layout["local_scratch_bits"]
    pending = 6 * frame
    # Exact normalization in the consumer pays for growing denominators.
    normalize = 4 * (1 + work["join_sum_operand_bits"])
    return dict(proposal_boundary_bits=state, traversal_slots_bits=pending,
                direct_bits=layout["direct_layout_bits"], normalize_slots_bits=normalize,
                scored_slots_bits=pending + normalize + layout["direct_layout_bits"]
                                  + layout["block_bits"] + mass_temp,
                answer_slots_bits=pending + normalize + layout["direct_layout_bits"]
                                  + layout["block_bits"])


def case(p, rows, l, r, T, *, full_tree=False, core=None):
    reference = independent(rows, l, r, T)
    path = [] if full_tree else None
    run = h.History(p, l, r, T)
    while run.state.clock < T:
        got = run.advance()
        block, weight = next(reference)
        assert got.block == block and got.probability == weight
        if full_tree:
            path.append(block)
    result = run.finish()
    assert result == next(reference) == g.direct(p, l, r, T)
    if core:
        assert result == core.oracle_coupled_2tape_nonoblivious(l, r, T)
    lean = h.History(p, l, r, T, score=False)
    assert lean.finish(bit_only=True) == g.direct(p, l, r, T, bit_only=True) == result[0] & 1
    assert lean.mass is None and lean.law.work == run.law.work and lean.checker.work == run.checker.work
    leaves = 0
    if full_tree:
        probability, leaves = exhaustive(p, l, r, T, tuple(path))
        assert run.mass == probability
    costs = dict(width=len(l), steps=T, proposal=dict(run.law.work), verifier=dict(run.checker.work),
                 mass_peak_bits=run.mass_peak, product_slots_bits=run.temp_bound,
                 layout=capacity(len(l), T, run.checker.work, run.temp_bound),
                 leaves_if_exhausted=leaves, **measure(run.mass))
    return result, run.mass, costs


def controls():
    # At the turn the stack holds [1,0,0] or [0,0,1]. Same counts,
    # same controller and same input access policy, different next symbol.
    p, _ = sweep()
    l1, l2, r = bytes([1, 0, 0, 0]), bytes([0, 0, 1, 0]), bytes(4)
    one, two = (h.History(p, l, r, 7) for l in (l1, l2))
    first = one.advance()
    two.advance()
    assert one.state == two.state
    options = tuple(one.law.offers(one.state))
    assert options == tuple(two.law.offers(two.state))
    assert len(options) == 3 and all(opt.probability == Fraction(1, 3) for opt in options)
    a, b = one.advance(), two.advance()
    assert a.block.events[0].read != b.block.events[0].read
    assert one.mass == two.mass == Fraction(1, 3)
    guard = h.Join(p, l1, r, 7)
    assert guard.compatible(first.block)
    guard._commit(first.block)
    assert guard.compatible(a.block) and not guard.compatible(b.block)
    wrong = a.block.before._replace(q=1)
    assert not guard.compatible(a.block._replace(before=wrong))
    e, *rest = a.block.events
    for mutation in (e._replace(read=e.read ^ 1), e._replace(write=e.write ^ 1),
                     e._replace(after=e.after._replace(dx=-e.after.dx)), e._replace(left_source=0)):
        assert not guard.compatible(a.block._replace(events=(mutation, *rest)))
    # Corrupt the exact join. This is deliberately confined to the audit.
    guard.cells[0] = 4
    assert guard.compatible(b.block) and not guard.compatible(a.block)
    return dict(matched_state=True, continuations=len(options), bad_fields_rejected=5,
                lost_order_changes_accepted_path=True)


def run():
    core = ev.load_core()
    assert ev.digest(PLAN) == "6157d14384232ce47de259048b3476e41b7d670fa521cdf86e1d8e42dbc901ae"
    assert ev.digest(Path(g.__file__)) == "90397b614d87598f02c57fa7644651afbd4c0780fc912307f7cf0eea2fc0a1ad"
    prog = g.coupled_program()
    rows = [ev.raw_s5(core, q, pair % 2, pair // 2) for q in range(120) for pair in range(4)]
    tiny = Counter()
    for w in (1, 2, 3):
        for data in product((0, 1), repeat=2 * w):
            for T in (0, 4, 8):
                _, mass, info = case(prog, rows, bytes(data[:w]), bytes(data[w:]), T,
                                     full_tree=True, core=core)
                tiny.update(cases=1, leaves=info["leaves_if_exhausted"], ambiguous=int(mass < 1))

    wall_cases = []

    def solve(l, r, T, _s5, meter):
        # The harness measures an answer-only pass. Score and audit are separate.
        l, r = bytes(l), bytes(r)
        answer, _, info = case(prog, rows, l, r, T, core=core)
        charge = info["layout"]["answer_slots_bits"]
        meter.alloc_reg(charge)
        full = h.History(prog, l, r, T, score=False).finish()
        meter.free_reg(charge)
        assert full == answer
        wall_cases.append(info)
        return full[:3]

    verdict = core.evaluate_coupled_2tape_solver(solve)
    assert len(verdict["records"]) == 4
    rng, fresh = Random(26122103), []
    for seed, states in ((26122101, 11), (26122102, 31)):
        data = ev.fresh(seed, states)
        program = g.Program.encode(data)
        for w in (6, 13, 27, 53):
            for _ in range(2):
                bits = bytes(rng.randrange(2) for _ in range(2 * w))
                _, _, info = case(program, data, bits[:w], bits[w:], w * w + 1)
                fresh.append(dict(seed=seed, **info))

    identity, identity_rows = sweep()
    exact = Counter()
    for w in (4, 8, 16, 32, 64):
        vectors = (product((0, 1), repeat=w) if w <= 8 else
                   ([0] * w, [1] * w, [i % 2 for i in range(w)]))
        for data in vectors:
            l, r = bytes(data), bytes(w)
            answer, mass, info = case(identity, identity_rows, l, r, 2 * w - 1, full_tree=w == 4)
            # The last read at cell zero also reflects the head.
            assert answer == (0, tuple(l), tuple(r), 2)
            assert mass == Fraction(1, comb(w - 1, sum(l[:-1])))
            exact.update(cases=1, leaves_at_four=info["leaves_if_exhausted"])
            if w >= 16 and mass < 1:
                exact[f"balanced_w{w}_denominator"] = mass.denominator
    return dict(exhaustive=tiny, sweep=exact, controls=controls(), wall=verdict,
                core_cases=wall_cases, fresh=fresh, regression=ev.regression())


def main():
    if sys.argv[1:] not in (["--record"], ["--check"]):
        raise SystemExit("use --record to create or --check to verify")
    receipt = run()
    files = (PLAN, Path(g.__file__), Path(h.__file__), Path(ev.__file__), Path(__file__), ev.HARNESS)
    receipt["sources"] = {p.name: ev.digest(p) for p in files}
    text = json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    if sys.argv[1] == "--record":
        with RECEIPT.open("x") as out:
            out.write(text)
    elif text != RECEIPT.read_text():
        raise SystemExit("receipt mismatch")
    print(receipt["exhaustive"], receipt["sweep"], receipt["wall"]["verdict"])
    for row in receipt["core_cases"]:
        print(row["width"], "b bounds", row["b_floor"], row["b_ceil"],
              "offers", row["proposal"]["offers"], "steps", row["proposal"]["proposal_steps"])


if __name__ == "__main__":
    main()
