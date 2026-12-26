"""Independent P0.1 conformance checks. Run with python3 -B, never -O."""

from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
from pathlib import Path
from random import Random
import subprocess
import sys

if __package__:
    from . import geometry as g
else:
    import geometry as g


HERE = Path(__file__).resolve().parent
WALL = HERE.parents[1] / "CAT_CAS/active/c_wall_2_multitape"
HARNESS = WALL / "moonshot_core/core_wall2_harness.py"
HARMONICS = WALL / "catalytic_2026/global_harmonics.py"
PLAN = HERE / "GEOMETRY_PLAN.md"
RECEIPT = HERE / "geometry_receipt.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_core():
    if not __debug__:
        raise RuntimeError("verification needs assertions")
    assert digest(PLAN) == "c0c4294f282db61f83264b7ad65152324ebbce1e6735d9c5f6f3f1d4243be9ad"
    assert digest(HARNESS) == "beb11727f7d5f6674272faa135d26280ff731e54c849a555df1661c288b07dcb"
    spec = spec_from_file_location("core", HARNESS)
    core = module_from_spec(spec)
    spec.loader.exec_module(core)
    return core


def raw_s5(core, q, a, b):
    q1, u = core.S5.step_lr(q, a ^ b)
    j, v = core.S5.step_rl(q1, b ^ u)
    return (j, u + 2 * v, int(u == j % 2) + 2 * int(v == j // 2 % 2),
            int(j % 8 == 3) + 2 * int(j // 4 % 8 == 5))


def physical(rows, left, right, steps):
    """Evaluator-only ordinary execution. It never receives compiled words."""
    tapes = [list(left), list(right)]
    width = len(left)
    writers = [[-1] * width for _ in range(2)]
    h, direction = [0, width - 1], [1, -1]
    q = reversals = 0
    for t in range(steps):
        a, b = tapes[0][h[0]], tapes[1][h[1]]
        prior = [writers[k][h[k]] for k in (0, 1)]
        q, write, move, pulse = rows[4 * q + a + 2 * b]
        for k in (0, 1):
            writers[k][h[k]] = t
            tapes[k][h[k]] = (write // 2**k) % 2
            if pulse & (1 << k) and t % max(2, width // 2) == k:
                direction[k] *= -1
                reversals += 1
            if move & (1 << k):
                target = h[k] + direction[k]
                if target not in range(width):
                    direction[k] *= -1
                    reversals += 1
                    target = min(width - 1, max(0, h[k] + direction[k]))
                h[k] = target
        yield g.Event(*prior, a + b * 2, write, g.Control(q, *h, *direction, reversals))
    yield q, tuple(tapes[0]), tuple(tapes[1]), reversals


def fresh(seed, states):
    r = Random(seed)
    return [(r.randrange(states), r.randrange(4), r.randrange(4), r.randrange(4))
            for _ in range(4 * states)]


def check_open(p, width, start, before, expected):
    # Derive a label only in the audit, after running the closed path.
    # Every external source becomes a port. Internal labels must survive.
    branch = n = 0
    want = []
    for e in expected:
        links = list(e[:2])
        for k in (0, 1):
            if links[k] < start:
                links[k] = g.EXTERNAL
                branch |= ((e.read >> k) & 1) << n
                n += 1
        want.append(g.Event(*links, *e[2:]))
    entry = g.open_entry(p, width, start, len(expected), before, branch)
    assert entry == g.Block(start, before, tuple(want), n)
    return n


def wire_budget(w, T):
    """Bit capacities for an explicit representation, separate from Python heap."""
    a = max(1, (w - 1).bit_length())
    r = max(1, (3 * T).bit_length())
    clock = max(1, T.bit_length())
    ctrl = 8 + 2 * a + 2 + r
    packed = (2 * w + 7) // 8
    label = 8 * g.array("Q").itemsize
    # Schedule with one block in flight. The small table holds both addresses,
    # source and bit for each possible first touch, and a validity bit per slot.
    n = min(g.BLOCK, T)
    event = 2 * label + 4 + ctrl
    port = 1 + (a + 1) + label + 1
    block = clock + ctrl + n * (event + 2 * port) + 4
    # Common controller pair, horizon and step, width, two flat addresses,
    # 11-bit word address, 16-bit word, read/write pairs, pulse clock, output index.
    common = 2 * ctrl + 2 * clock + 5 * (a + 1) + 11 + 16 + 4
    # Two source temporaries, local slot counters, branch, block length and lane.
    local = 2 * label + 2 * 4 + 8 + 3 + 1
    result = 8 + 2 * w + r
    return dict(
        control_bits=ctrl, output_payload_bits=result, packed_rows_bytes=packed,
        writer_bytes=2 * w * (label // 8), minimum_fixed_label_bits=2 * w * clock,
        block_bits=block, common_scratch_bits=common, local_scratch_bits=local,
        direct_layout_bits=8 * packed + common + result,
        compiler_layout_bits=8 * packed + 2 * w * label + common + result + block + local,
    )


def audit_case(p, rows, left, right, T, counts, core=None):
    w = len(left)
    # Candidate executes first. The independent interpreter only sends data to checks.
    run = g.Geometry(p, left, right, T)
    ref = physical(rows, left, right, T)
    before = g.Control(0, 0, w - 1, 1, -1, 0)
    counts.update(cases=1, steps=T, packed_input_bit_loads=2 * w, full_output_bits=2 * w)
    for start in range(0, T, g.BLOCK):
        n = min(g.BLOCK, T - start)
        block = run.take(n)
        expected = tuple(next(ref) for _ in range(n))
        first = check_open(p, w, start, before, expected)
        assert block == g.Block(start, before, expected, first), (w, T, start)
        counts.update(blocks=1, first_reads=first, internal_reads=2 * n - first)
        for t, e in enumerate(expected, start):
            for lane, source in enumerate(e[:2]):
                assert source < t
                counts["input_edges" if source == -1 else
                       "cross_block_edges" if source < start else "internal_edges"] += 1
                counts["same_value_writes"] += int((e.read ^ e.write) >> lane & 1 == 0)
        before = expected[-1].after
    final = next(ref)
    assert run.finish() == final == g.direct(p, left, right, T)
    assert run.control == before
    assert g.Geometry(p, left, right, T).finish(bit_only=True) == final[0] & 1
    assert g.direct(p, left, right, T, bit_only=True) == final[0] & 1
    if core:
        assert final == core.oracle_coupled_2tape_nonoblivious(left, right, T)
    if T:
        # A cold request at the end, with a generally different block alignment.
        start = max(0, T - g.BLOCK)
        late = g.cold_block(p, left, right, T, start, T - start)
        again = physical(rows, left, right, T)
        ctl = g.Control(0, 0, w - 1, 1, -1, 0)
        for _ in range(start):
            ctl = next(again).after
        assert late.start == start and late.before == ctl
        assert late.events == tuple(next(again) for _ in range(T - start))
        counts.update(cold_calls=1, cold_prefix_steps=start, cold_returned_steps=T - start)
    return final


def controls():
    # At time 4 the left head returns to cell 0 after bouncing at cell 2.
    # The right head visits its initial cell only at time 0.
    def test(left_bit, right_bit, cut=False):
        rows = []
        for state, pair in product(range(6), range(4)):
            q = state + 1 if state < 4 else 4 + pair % 2
            write = left_bit + 2 * right_bit if state == 0 else 0
            rows.append((q, write, 3 if state == 0 else 1, 0))
        p = g.Program.encode(rows)
        run = g.Geometry(p, bytes(3), bytes(3), 5)
        run.take(4)
        if cut:
            # Fault injection is isolated here. Reset just one edge to its initial input.
            run.cells[0] &= ~1
            run.owner[0] = 0
        event, = run.take(1).events
        assert event.left_source == (-1 if cut else 0)
        expected = g.direct(p, bytes(3), bytes(3), 5)
        assert (run.finish() != expected) == cut
        return run.control.q & 1

    results = [test(1, 0), test(0, 0), test(1, 1), test(1, 0, cut=True)]
    assert results == [1, 0, 1, 0]
    return dict(zip(("original", "causal_edit", "irrelevant_edit", "cut"), results))


def invalid_inputs(program):
    args = (program, b"\0", b"\0", 1)
    requests = [
        lambda: g.Geometry(*args, trace=()),
        lambda: g.Geometry(*args, writers=[]),
        lambda: g.Geometry(*args, answer=0),
        lambda: g.Geometry(program, bytearray(1), b"\0", 1),
        lambda: g.Geometry(program, b"\2", b"\0", 1),
        lambda: g.Geometry(program, b"\0", b"", 1),
        lambda: g.Geometry(*args[:3], -1),
        lambda: g.Geometry(*args).take(2),
        lambda: g.cold_block(*args, 1, 1),
        lambda: g.Program(b"\1" * 8),
        lambda: g.Program(b"\0\x40" * 4),
        lambda: g.open_entry(program, 1, 0, 1, g.Control(0, 0, 0, 1, -1, 0), 4),
    ]
    for request in requests:
        try:
            request()
        except (ValueError, TypeError):
            continue
        raise AssertionError("invalid interface accepted")
    return len(requests)


def run_checks():
    core = load_core()
    p = g.coupled_program()
    rows = [raw_s5(core, q, a, b) for q, b, a in product(range(120), range(2), range(2))]
    assert p == g.Program.encode(rows)
    ledger = {}
    tiny = Counter()
    for w in (1, 2, 3):
        for data in product((0, 1), repeat=2 * w):
            for T in (0, 1, 4, 5, 9):
                audit_case(p, rows, bytes(data[:w]), bytes(data[w:]), T, tiny, core)
    ledger["exhaustive"] = tiny

    def solve(left, right, T, _group, meter):
        l, r = bytes(left), bytes(right)
        w = len(l)
        charge = wire_budget(w, T)["compiler_layout_bits"]
        meter.alloc_reg(charge)
        answer = g.Geometry(p, l, r, T).finish()
        meter.free_reg(charge)
        # Recompute separately for edge-by-edge conformance and the reversal count.
        assert answer == audit_case(p, rows, l, r, T, ledger.setdefault(f"core{w}", Counter()), core)
        return answer[:3]

    wall = core.evaluate_coupled_2tape_solver(solve)
    assert len(wall["records"]) == 4
    rng = Random(26122063)
    programs = {"S5": sha256(p.code).hexdigest()}
    for seed, states in ((26122061, 7), (26122062, 23)):
        other = fresh(seed, states)
        prog = g.Program.encode(other)
        programs[str(states)] = sha256(prog.code).hexdigest()
        for w in (5, 11, 29, 61):
            stats = ledger[f"fresh{states}_w{w}"] = Counter()
            for _ in range(3):
                bits = bytes(rng.randrange(2) for _ in range(2 * w))
                audit_case(prog, other, bits[:w], bits[w:], w * w + 3, stats)
    total = sum(ledger.values(), Counter())
    assert total["first_reads"] == total["input_edges"] + total["cross_block_edges"]
    assert total["internal_reads"] == total["internal_edges"]
    assert total["first_reads"] + total["internal_reads"] == 2 * total["steps"]
    assert total["cold_prefix_steps"] + total["cold_returned_steps"] == total["steps"]
    assert total["cross_block_edges"] > 0 and total["same_value_writes"] > 0
    return dict(arm_counts=ledger, total=total, wall=wall, program_hashes=programs,
                layout={str(w): wire_budget(w, w * w) for w in (8, 16, 32, 64)},
                interventions=controls(), invalid_rejected=invalid_inputs(p))


def regression():
    assert digest(HARMONICS) == "0a869ab93cf456cf50c8a0e60f592bb264bc009a9a5b5e74ce67fe01f94196f8"
    subprocess.run([sys.executable, "-B", "-W", "error", str(HARMONICS), "--check"],
                   check=True, stdout=subprocess.DEVNULL)
    receipt = HARMONICS.with_suffix(".json")
    data = json.loads(receipt.read_bytes())
    counts = [data[k] for k in ("width2", "width3")]
    observed = {k: sum(row[k] for row in counts) for k in
                ("exact_inputs", "valid", "dropped_past_bad_count", "dropped_past_bad_output")}
    assert tuple(observed.values()) == (19, 19, 0, 14)
    return dict(receipt=digest(receipt), **observed)


def main():
    if sys.argv[1:] not in (["--record"], ["--check"]):
        raise SystemExit("use --record for a new receipt or --check to replay")
    result = run_checks()
    result["previous"] = regression()
    sources = [PLAN, HARNESS, HARMONICS, Path(g.__file__), Path(__file__)]
    result["sources"] = {s.name: digest(s) for s in sources}
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if sys.argv[1] == "--record":
        with RECEIPT.open("x") as out:
            out.write(text)
    elif text != RECEIPT.read_text():
        raise SystemExit("receipt mismatch")
    print(result["total"], result["wall"]["verdict"], result["interventions"])


if __name__ == "__main__":
    main()
