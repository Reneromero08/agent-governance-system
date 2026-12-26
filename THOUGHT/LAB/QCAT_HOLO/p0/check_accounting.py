"""P0.5. Compare the complete public service with independent execution and mass."""

from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from random import Random
import sys
from unittest.mock import patch

import check_geometry as ev
import check_history as hist
import check_observer as obs
import check_runtime as kernel
import cost_observer
import direct
import runtime as rt
import service


g, o = ev.g, rt.o
HERE = Path(__file__).resolve().parent
RECEIPT = HERE / "accounting_receipt.json"


def pins():
    result = kernel.sources()
    for name in ("ACCOUNTING_PLAN.md", "check_history.py", "direct.py", "service.py",
                 "check_accounting.py", "runtime_receipt.json", "cost_observer.py",
                 "cost_geometry.py", "GEOMETRY_PLAN.md"):
        result["QCAT_HOLO/p0/" + name] = ev.digest(HERE / name)
    assert result["QCAT_HOLO/p0/ACCOUNTING_PLAN.md"] == "7df6918634d50c1575eeae2df56a8c68eb8d0e87a872bb9b71c75313be9011e4"
    assert result["QCAT_HOLO/p0/runtime.py"] == "e5124ee2e7f506bf25bebb05067205ea40f9742c0e189e80f9759cbdd236362d"
    for path in (ev.HARMONICS, ev.HARMONICS.with_suffix(".json")):
        result[str(path.relative_to(HERE.parents[1]))] = ev.digest(path)
    return result


def slots(p, w, T, work, count):
    """Named payload slots. Use measured host peaks for actual process costs."""
    geo = ev.wire_budget(w, T)
    history = hist.capacity(w, T, work, work["mass_product_slots"])
    clock = max(1, T.bit_length())
    # The crossing time is fixed by the cut. One control, counts, pending modes
    # and both rows suffice for the classical, padded, untrimmed transfer.
    s = history["proposal_boundary_bits"] - clock + 2*w
    local = geo["common_scratch_bits"] + geo["block_bits"] + geo["local_scratch_bits"]
    # Compiler projection data held during terminal table construction.
    emitted = 8 * (work["projected_bytes"] + work["decoder_bytes"] + work["mapping_bytes"])
    # These payload counts do not model dict capacity or Python stack space.
    n = ((T - 1) % 4) + 1
    key = 2*n + 1
    table = work["terms"] * (key + 2*count)
    return dict(readonly_symbols=2*w, readonly_input_bytes=2*w,
                source_program_bytes=len(p.code), projected_payload_bits=emitted,
                packed_mutable_bits=8 * geo["packed_rows_bytes"], padded_cut_bits=s,
                cut_log2_chi_plus_one_ceil=s+1, local_open_entry_slots=local,
                history_slots=history, verdict_table_slots=table,
                loan_dirty=2, debt_clean=2, byte_padding_clean=4, private_target=count+1,
                direct_packed_query_slots=geo["common_scratch_bits"] +
                8 * geo["packed_rows_bytes"] + count)


def unencode(p):
    for i in range(0, len(p.code), 2):
        q, flags = p.code[i:i+2]
        yield q, flags % 4, flags // 4 % 4, flags // 16


def audit_call(p, rows, left, right, T, question, expected, initial):
    """Observe each committed block after the real method returns to the audit hook."""
    pr = o.project(p, question, Counter())
    assert obs.invariant(rows, pr, question)
    reference = hist.independent(rows if pr.program == p else list(unencode(pr.program)),
                                 left, right, T)
    advance = o.h.History.advance
    mass, blocks, full, prior = Fraction(1), 0, None, None

    def compare(engine):
        nonlocal mass, blocks, full, prior
        assert engine.law.program == pr.program
        offer = advance(engine)
        block, weight = next(reference)
        assert (offer.block, offer.probability) == (block, weight)
        blocks += 1
        mass *= weight
        if engine.state.clock == T:
            prior = block.before if len(block.events) == 1 else block.events[-2].after
            full = next(reference)
            assert engine.checker.answer() == full
        return offer

    bank = bytearray([initial])
    with patch.object(o.h.History, "advance", compare):
        result = rt.solve(p, left, right, T, question, bank, score=True)
    assert bank[0] == initial and result.valid_mass == mass > 0
    assert full is not None and blocks == (T + 3) // 4
    if pr.program == p:
        assert full == expected
    want = obs.filter_bits((expected[0] & 1, expected[1][0]), question)
    assert result.answer == want
    assert cost_observer.direct(p, left, right, T, question) == want
    assert direct.byte_rows(p, left, right, T, question) == want
    via, via_cost = o.observe(p, left, right, T, question, direct=True)
    assert via == want
    # Raw last head position for the packed specialist, even when projection differs.
    if pr.program != p:
        path = list(ev.physical(rows, left, right, T))
        prior = path[-3].after if T > 1 else g.Control(0, 0, len(left)-1, 1, -1, 0)
    work = result.work
    assert work["complete_terms"] == work["terms"] and work["operations"] == 8 * work["terms"]
    assert work["packed_writes"] == 2*T and not work["rollback_writes"]
    assert work["probes"] == 2 * work["terms"] * work["selected_probes"]
    add = int(bool(question & o.CELL))
    return dict(answer=want, blocks=blocks, original_program=pr.program == p,
                mass=hist.measure(mass), service=dict(work),
                slots=slots(p, len(left), T, work, len(want)),
                projected_direct=dict(via_cost),
                direct=dict(packed_input_reads=2*len(left), byte_input_reads=4*len(left),
                            packed_cell_reads=2*T + add*int(prior.x != 0), packed_writes=2*(T-1),
                            byte_cell_reads=2*T + add, byte_writes=2*(T-1)+add*int(prior.x == 0),
                            transitions=T),
                input_packed_and_probe_reads=work["validation_reads"] + work["packing_reads"] +
                work["input_reads"] + work["packed_reads"] + work["probe_row_reads"] +
                work["probe_local_reads"])


def exercise(rows, left, right, T, initial, core=None):
    p = g.Program.encode(rows)
    events = list(ev.physical(rows, left, right, T))
    expected = events.pop()
    assert expected == g.direct(p, left, right, T)
    if core:
        assert p == g.coupled_program()
        assert expected == core.oracle_coupled_2tape_nonoblivious(left, right, T)
    route = tuple((e.after.x, e.after.y, e.after.dx, e.after.dy) for e in events)
    # Independently complete the original program, including irrelevant output lanes.
    assert o.h.History(p, left, right, T, score=False).finish() == expected
    report = dict(width=len(left), horizon=T, initial=initial, output_low=expected[0] & 1,
                  left0=expected[1][0], reversals=expected[3])
    for key, q in (("low", o.LOW), ("both", o.BOTH)):
        report[key] = audit_call(p, rows, left, right, T, q, expected, initial)
    return report, route


def controls():
    edits = {}
    for name, u, v in (("original", 1, 0), ("causal_edit", 0, 0), ("irrelevant_edit", 1, 1)):
        rows = [((s+1 if s < 4 else 4 + read % 2), (u + 2*v if s == 0 else 0),
                 (3 if s == 0 else 1), 0) for s, read in product(range(6), range(4))]
        report, _ = exercise(rows, bytes(3), bytes(3), 5, 3)
        edits[name] = report["low"]["answer"][0]
    edits["cut"] = ev.controls()["cut"]
    assert edits == {"original": 1, "causal_edit": 0, "irrelevant_edit": 1, "cut": 0}
    parity = [(q ^ (read & 1), read, 1, 0) for q, read in product(range(2), range(4))]
    probes = []
    for first in (0, 1):
        data = bytes([first]) + bytes(i % 2 for i in range(1, 64))
        report, _ = exercise(parity, data, bytes(64), 64, first)
        assert report["both"]["answer"] == direct.parity_sweep(data)
        probes.append(dict(answer=report["both"]["answer"], service=report["both"]["service"],
                           direct_input_reads=65, sum_bits=7))
    assert probes[0]["answer"] != probes[1]["answer"]
    args = ["--left", "100", "--right", "110", "--horizon", "8", "--question", "both",
            "--loan", "3", "--score", "--program"]
    out = service.run(args + ["coupled"])
    assert out == service.run(args + [g.coupled_program().code.hex()])
    assert out["answer"] == (1, 1) and out["returned_byte"] == 3
    return dict(edits=edits, parity=probes, cli=out)


def run():
    core = ev.load_core()
    sources = pins()
    result = dict(sources=sources, regression=ev.regression(), controls=controls())
    rows = [ev.raw_s5(core, q, k % 2, k // 2) for q in range(120) for k in range(4)]
    rng, wall, fresh = Random(20261209), [], []
    for w in (8, 16, 32, 64):
        for trial in range(2):
            bits = bytes(rng.randint(0, 1) for _ in range(2*w))
            info, _ = exercise(rows, bits[:w], bits[w:], w*w, (2*trial + w.bit_length()) % 4, core)
            assert info["both"]["original_program"] and info["low"]["original_program"]
            assert info["both"]["mass"] == info["low"]["mass"]
            wall.append(info)
    rng = Random(26122403)
    for seed, size in ((26122401, 19), (26122402, 41)):
        rows = ev.fresh(seed, size)
        changed, holdouts = [], []
        for w in (9, 18, 33, 49):
            paths = []
            for trial in range(2):
                bits = bytes(rng.randrange(2) for _ in range(2*w))
                case, path = exercise(rows, bits[:w], bits[w:], w*w+1, (trial + w) % 4)
                holdouts.append(case)
                paths.append(path)
            changed.append(paths[0] != paths[1])
        assert any(changed), "fresh controller never changed routes"
        fresh.append(dict(seed=seed, states=size, changed_pairs=changed, cases=holdouts))
    assert sources == pins()
    result.update(wall=wall, fresh=fresh)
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
    print(result["regression"], [x["changed_pairs"] for x in result["fresh"]])
