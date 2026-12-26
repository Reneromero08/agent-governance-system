"""Independent check of the cut, selected jobs and paired comparison.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B settle_audit.py
OFF_MOONSHOT: bounded observer benchmark under the QCH P0 contract
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
from struct import pack
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[3]
sys.path.insert(0, str(LAB))
from FORMALGEN.formalgen.obligations import assess
from QCAT_HOLO.p0.geometry import Geometry, Program, coupled_program


def job(seed, width, coupled):
    rng = Random(seed)
    rows = [bytes([rng.randrange(2) for _ in range(width)])
            for _ in range(2)]
    if coupled:
        program = coupled_program()
    else:
        ops = []
        for j in range(240):
            u = (rng.randrange(120), rng.randrange(64))
            v = (rng.randrange(120), rng.randrange(64))
            ops.extend([u, v if ((j//2) ^ j) & 1 else u])
        program = Program(bytes(item for op in ops for item in op))
    g = Geometry(program, *rows, width*width)
    merges = toggles = 0
    examples = {}
    while g.time < g.horizon:
        block = g.take(4)
        q = block.before.q
        for event in block.events:
            pair = 8*q + 2*(event.read & 2)
            u, v = (int.from_bytes(program.code[i:i+2], "little") for i in (pair, pair+2))
            equal = u == v
            examples.setdefault(equal, (u, v))
            toggles += event.read & 1
            merges += equal
            q = event.after.q
    q, left, _, _ = g.finish()
    answer = (q & 1) | (left[0] << 1)
    wire = pack("<960s64s64sB", program.code, *rows, width)
    return wire, answer, merges, toggles, examples


def compare():
    raw = json.loads((HERE/"settle_runs.json").read_bytes())
    pairs = json.loads((HERE/"settle_pairs.json").read_bytes())
    summary = json.loads((HERE/"settle_summary.json").read_bytes())
    guests, runs = raw["guest"], raw["counts"]
    assert len(guests) == len(runs) == 56
    examples, result, expect = {}, {}, bytearray()
    for i, (width, start) in enumerate(((16,41971), (64,41981), (16,41991), (64,42001))):
        name = f"{'coupled' if i<2 else 'merging'}-{width}-{start}..{start+2}"
        group = summary["strata"][name]
        keys, visits = [], 0
        for seed in range(start, start+3):
            wire, answer, merges, toggles, seen = job(seed, width, i < 2)
            examples.update(seen)
            visits += merges
            for d in (164,165):
                key = f"{seed}.{d&1}"
                keys.append(key)
                expect.extend([answer, d])
                assert raw["jobs"][key] == dict(packet=sha256(wire+bytes([d])).hexdigest(),
                        loan=d, answer=answer, merges=merges, toggles=toggles, steps=width**2)

        def min_count(prefix, key):
            return min(trace[key][0] for k,trace in runs.items() if k.startswith(prefix))

        ratios, late = [], []
        for key in keys:
            direct = min_count("direct", key)
            early = min_count("early", key)
            best_late = min_count(("parity","save"), key)
            ratios.append(early/direct)
            late.append(early/best_late)
            for k in guests:
                n = 0 if k.startswith("direct") else 2*width**2 if k.startswith("early") else width**2+1
                assert runs[k][key][2] == n
        assert group["paired_instruction_ratios"] == ratios and group["early_over_deferred"] == late
        assert pairs["rows"][name]["candidate"]["value"] == max(ratios)
        times = raw["timing"][name]["elapsed_ns"]
        winner = lambda f: min((k for k in times if k.startswith(f)), key=lambda k: median(times[k]))
        a, b = winner("early"), winner("direct")
        assert group["wall_ratios"] == [x/y for x,y in zip(times[a],times[b])]
        # Hold layout, compiler and selector constant before changing repayment time.
        matched = {}
        for other in ("direct", "save", "parity"):
            comp = []
            for arm in (k for k in guests if k.startswith("early")):
                kind, layout, opt = arm.split("-")
                control = other if other == "direct" else kind.replace("early",other)
                twin = f"{control}-{layout}-{opt}"
                comp.extend(runs[arm][k][0]/runs[twin][k][0] for k in keys)
            matched[other] = dict(pairs=len(comp), early_wins=sum(x<1 for x in comp),
                                  minimum=min(comp), median=median(comp), maximum=max(comp))
        result[name] = dict(merging_visits=visits, steps=3*width**2,
                            early_direct_wins=sum(x<1 for x in ratios),
                            early_deferred_wins=sum(x<1 for x in late), matched=matched)
    reverse = bytes(v ^ (255 if i%2 else 0) for i,v in enumerate(expect))
    for first, flipped, seal in raw["returns"].values():
        assert bytes.fromhex(first) == expect and bytes.fromhex(flipped) == reverse
        assert seal == sha256(expect[1::2] + reverse[1::2]).hexdigest()

    # This is a local channel starting with no earlier unpaid debt. It does
    # not count independent bits across repeated visits of the same loan.
    assert examples.keys() == {False, True}
    cuts = {}
    for same, ops in sorted(examples.items()):
        for paid in (False, True):
            data = [dict(future=[op], permutation=[0,1] if paid or i == 0 else [1,0])
                    for i,op in enumerate(ops)]
            check = assess(data)
            assert check["plan"]["bits"] == int(not (same and paid))
            assert check["proof"]["kernel"] == "lean_kernel_verified"
            key = ("equal" if same else "different") + ("_paid" if paid else "_due")
            cuts[key] = dict(input=data, decision=check)
    return dict(strata=result, cuts=cuts)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with checks enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = compare()
    receipt = HERE/"settle_audit.json"
    if args.record:
        with receipt.open("x", encoding="ascii") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
    assert result == json.loads(receipt.read_bytes())
    for k, r in result["strata"].items():
        print(k, r["merging_visits"], "/", r["steps"], r["matched"]["direct"])
    print("Four live FormalGen cuts and all QCH jobs agree.")
