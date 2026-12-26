"""P0.4 conformance, linear-extension checks and synchronous interruption audit."""

from collections import Counter
from itertools import product
import json
from pathlib import Path
from random import Random
import sys
from unittest.mock import patch

if __package__:
    from . import check_geometry as ev, check_observer as co, runtime as rt
else:
    import check_geometry as ev
    import check_observer as co
    import runtime as rt

o, g = rt.o, ev.g
HERE = Path(__file__).resolve().parent
RECEIPT = HERE / "runtime_receipt.json"


def sources():
    pins = co.sources()
    for name in ("RUNTIME_PLAN.md", "runtime.py", "check_runtime.py", "observer_receipt.json"):
        pins["QCAT_HOLO/p0/" + name] = ev.digest(HERE / name)
    assert pins["QCAT_HOLO/p0/RUNTIME_PLAN.md"] == "6074c07fe9eb976ca2f9634fc8a6ac4bdd9523ffdb6e8d6e7c65d8fb3c67a896"
    assert pins["QCAT_HOLO/p0/observer.py"] == "6538b2fed379d635d660f1870ecc5e331a99c120f9507d7dfc1ffe43df7b78c8"
    return pins


def coherent():
    """Use signed integer coefficients at a common scale of 1/2. No floating point."""
    totals = Counter()
    vectors = {
        "reference": [(d, d, 1) for d in range(4)],
        "logical": [(0, 0, 1), (0, 3, -1), (1, 1, 1), (1, 2, 1)],
    }
    for x, y, tag in product(range(2), range(2), range(8)):
        predicate = (x, y).__getitem__
        images = {}
        for start, dirty in product(range(8), range(4)):
            byte = bytearray([dirty])
            out = rt._square(byte, start, tag, predicate, Counter(), None)
            assert byte[0] == dirty and out == start ^ (tag if x and y else 0)
            images[dirty, start] = byte[0], out
            totals["basis_columns"] += 1
        assert len(set(images.values())) == 32
        for start in range(8):
            for name, vector in vectors.items():
                expected = {(r, d, start ^ (tag * x * y)): sign for r, d, sign in vector}
                measured = {(r, *images[d, start]): sign for r, d, sign in vector}
                assert measured == expected
                # Same basis labels and absolute values. The relative sign is wrong.
                wrong = {key: (-s if key[1] == 0 else s) for key, s in measured.items()}
                assert set(wrong) == set(expected) and wrong != expected
                assert any(wrong[k] == expected[k] for k in expected)
                totals[name] += 1
                totals["phase_mutants_rejected"] += 1
    return dict(totals)


def rejected(function, error=ValueError):
    try:
        function()
    except error:
        return
    raise AssertionError("published a failed observation")


def failures(p):
    cases = Counter()
    args = (p, bytes([1, 0, 0]), bytes([1, 1, 0]), 8, o.BOTH)
    rng = Random(20261209)
    first = bytes(rng.randrange(2) for _ in range(16))
    active = rt.prepare(p, first[:8], first[8:], 64, o.BOTH)
    assert active.contract.mask & 0x155 and active.contract.mask & 0xaa
    # At T=0 the only word necessarily matches on both sides.
    constant = rt.prepare(p, bytes([1]), bytes([0]), 0, o.BOTH)
    for d in range(4):
        bank = bytearray([d])
        job = rt.prepare(*args)
        rejected(lambda: rt._publish(job, bank, 4, Counter(complete_terms=len(job.contract.verdicts))))
        cases["premature_publication"] += 1
        unknown = job._replace(contract=o.Contract(0, False, {0: (None, 1)}))
        rejected(lambda: rt._finish(unknown, bank, Counter()))
        assert bank == bytearray([d])
        cases["unresolved"] += 1
        # A nonzero first edge is due when the probe mechanism stops working.
        # No subsequent probe is available, including during recovery.
        work = Counter()
        read = o.read_probes

        def fail_while_owed(checker, mask, meter):
            if bank[0] >> 2 or work["probe_failed"]:
                work["probe_failed"] += 1
                raise OSError("unavailable")
            return read(checker, mask, meter)

        with patch.object(o, "read_probes", fail_while_owed):
            rejected(lambda: rt._finish(active, bank, work), OSError)
        assert work["probe_failed"] == 1 and work["probe_row_reads"] > 0
        assert work["rollback_writes"] == 1 and bank == bytearray([d])
        cases["probe_unavailable"] += 1
        with patch.object(job.run, "advance", side_effect=ValueError("bad join")), \
                patch.object(rt, "_publish", side_effect=AssertionError("early publication")):
            rejected(lambda: rt._finish(job, bank, Counter()))
        assert bank == bytearray([d])
        cases["failed_last_join"] += 1
        with patch.object(rt, "_corner", return_value=0):
            rejected(lambda: rt._finish(constant, bank, Counter()))
        assert bank == bytearray([d])
        cases["disabled_corner"] += 1
        original = rt._toggle
        edges = []

        def missing_inverse(buf, edge):
            edges.append(edge)
            if len(edges) != 4:
                original(buf, edge)

        work = Counter()
        with patch.object(rt, "_toggle", missing_inverse):
            rejected(lambda: rt._finish(constant, bank, work))
        assert len(edges) == 4 and work["rollback_writes"] == 1 and bank == bytearray([d])
        cases["missing_inverse"] += 1
        # Fresh retry from the original public inputs on the same repaired byte.
        result = rt.solve(*args, bank)
        assert result.answer == (1, 1) and bank == bytearray([d])
        cases["fresh_retry"] += 1
    for invalid in (bytearray(), bytearray([4]), bytearray([255]), bytearray(2), bytes(1)):
        saved = bytes(invalid)
        rejected(lambda: rt.solve(*args, invalid))
        assert bytes(invalid) == saved
        cases["invalid_loans"] += 1
    for extra in ("trace", "answers", "route", "history", "initial_loan"):
        rejected(lambda: rt.solve(*args, bytearray(1), **{extra: ()}), TypeError)
        cases["advice_rejected"] += 1
    return dict(cases)


def verify_job(args, expected, totals, *, cuts=False):
    """The evaluator may reuse compilation. Never treat this as free for service costs."""
    job = rt.prepare(*args, score=True)
    lookup = Counter()
    assert rt.lookup(job, lookup) == expected
    results = []
    nops = 8 * len(job.contract.verdicts)
    for dirty in range(4):
        byte = bytearray([dirty])
        if cuts:
            for stop in range(nops + 1):
                work = Counter()
                rejected(lambda: rt._finish(job, byte, work, cut=stop), rt.Interrupted)
                assert byte == bytearray([dirty]) and work["operations"] == stop
                totals["interruptions"] += 1
                totals["nonempty_repairs"] += work["rollback_writes"]
                totals["cut_operations"] += stop
        work = Counter()
        tag = rt._stage(job, byte, work)
        assert byte == bytearray([dirty]) and not work["rollback_writes"]
        assert work["operations"] == nops
        assert work["nonzero_edges"] >= 4 and work["predicates"] == nops // 2
        results.append((byte, tag, work))
    # No publication while the last join is pending.
    if job.run.state.clock < args[3]:
        job.run.advance()
    for d, (byte, tag, work) in enumerate(results):
        assert rt._publish(job, byte, tag, work) == expected
        assert byte[0] == d and work == results[0][2]
        totals["loans"] += 1
    totals["contracts"] += 1
    assert 0 < job.run.mass <= 1
    return job, dict(results[0][2]), dict(lookup)


def case(p, rows, l, r, steps, totals, *, core=None, small=False):
    result = list(ev.physical(rows, l, r, steps))[-1]
    if core:
        assert result == core.oracle_coupled_2tape_nonoblivious(l, r, steps)
    answer = (result[0] % 2, result[1][0])
    for request in (co.REQUESTS if small else (o.BOTH,)):
        args = (p, l, r, steps, request)
        expected = co.filter_bits(answer, request)
        job, work, lookup = verify_job(args, expected, totals, cuts=small)
        # A separate unscored service recomputes everything from its public inputs.
        byte = bytearray([totals["cases"] % 4])
        fresh = rt.solve(*args, byte)
        assert fresh.answer == expected and byte[0] == totals["cases"] % 4
        assert fresh.valid_mass is None
        for key, count in work.items():
            assert fresh.work[key] == count
        totals["fresh_services"] += 1
    if job.run.law.program == p:
        actual = job.run.checker.answer()
    else:
        actual = o.h.History(p, l, r, steps, score=False).finish()
    assert result == actual
    totals["cases"] += 1
    return dict(width=len(l), horizon=steps, both=answer, stage=work, lookup=lookup,
                terms=len(job.contract.verdicts), mass_peak_bits=job.run.mass_peak,
                mass_product_slots=job.run.temp_bound, service=dict(fresh.work))


def run():
    core = ev.load_core()
    p = g.coupled_program()
    rows = [ev.raw_s5(core, q, k % 2, k // 2) for q in range(120) for k in range(4)]
    assert p == g.Program.encode(rows)
    result = dict(sources=sources(), coherent=coherent(), faults=failures(p))
    tiny, large = Counter(), Counter()
    for w in (1, 2, 3):
        for bits in product((0, 1), repeat=2 * w):
            for t in (0, 4, 5, 8):
                case(p, rows, bytes(bits[:w]), bytes(bits[w:]), t, tiny, small=True, core=core)
    rng = Random(20261209)
    wall, holdouts = [], []
    for w in (8, 16, 32, 64):
        for _ in range(2):
            data = bytes(rng.randint(0, 1) for _ in range(2 * w))
            wall.append(case(p, rows, data[:w], data[w:], w*w, large, core=core))
    rng = Random(26122303)
    for seed, size in ((26122301, 17), (26122302, 37)):
        program = ev.fresh(seed, size)
        for w in (7, 15, 31, 47):
            for _ in range(2):
                bits = bytes(rng.randrange(2) for _ in range(2 * w))
                info = case(g.Program.encode(program), program, bits[:w], bits[w:], w*w + 2, large)
                holdouts.append(dict(seed=seed, **info))
    result.update(tiny=dict(tiny), large=dict(large), wall=wall, holdouts=holdouts)
    return json.loads(json.dumps(result))


if __name__ == "__main__":
    if sys.argv[1:] not in (["--check"], ["--record"], ["--show"]):
        raise SystemExit("use --check, --record or --show")
    result = run()
    if sys.argv[1] == "--check":
        assert json.loads(RECEIPT.read_bytes()) == result
    elif sys.argv[1] == "--record":
        with RECEIPT.open("x") as out:
            out.write(json.dumps(result, sort_keys=True, indent=2) + "\n")
    else:
        print(json.dumps(result, sort_keys=True, indent=2))
    print({k: result[k] for k in ("tiny", "large", "coherent", "faults")})
