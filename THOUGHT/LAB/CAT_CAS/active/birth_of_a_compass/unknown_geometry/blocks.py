"""Check the same-card construction, the per-block reader and the oracle bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B blocks.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from random import Random
import re
import subprocess

from blind import design, possibilities
from decoder import candidates, resolve
from deeper import HERE, recover
from panels import Bench, bench, pop
from proof import certify_lean_source, find_lean_binary
from relay_world import instrument, observe
from rejections import demand


LOW, HIGH = "++++++...+...++++...+...+++++....+..++++....+..", "++++++..+....++++..+....++++..+..+..+++...++..."
SOURCE = (1, 1, 2, 2, 6, 12, 24)
RECEIVER = (1, 1, 4, 6, 12, 24)


def sources():
    paths = ("blocks.py", "Blocks.lean", "Hierarchy.lean", "proof.json",
             "relay.json", "relay_world.py", "blind.py", "decoder.py",
             "test_relay.py", "deeper.py", "panels.py", "holdout.json")
    return {k: sha256((HERE/k).read_bytes()).hexdigest() for k in paths}


def audit():
    extra = (HERE/"Blocks.lean").read_text(encoding="utf-8")
    before = (HERE/"Hierarchy.lean").read_text(encoding="utf-8")
    demand(extra.count("import Hierarchy") == 1, "Expected one theorem import")
    audited = extra.replace("import Hierarchy", before)
    result = certify_lean_source(audited, timeout_seconds=150)
    demand(result.passed and result.status == "lean_kernel_verified",
           (result.audit_errors, result.compiler_output[-1800:]))
    old, new = {}, {}
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(r"'(Relay|Hierarchy)\.(\w+)' (?:does not depend on any axioms"
                         r"|depends on axioms: \[(.*)\])", line)
        demand(m, line)
        out = old if m[1] == "Hierarchy" else new
        deps = m[3].split(", ") if m[3] else []
        demand(m[2] not in out and set(deps) <= {"propext", "Classical.choice", "Quot.sound"}, line)
        out[m[2]] = deps
    demand(old == json.loads((HERE/"proof.json").read_bytes())["dependencies"], "Inherited proof")
    names = re.findall(r"^theorem (\w+)", extra, re.M)
    demand(names == list(new) and len(new) == 18 and not new["indistinguishable"]
           and {"lowerBound", "sharp", "stockLaw", "sameCards"} <= set(new), "Proof audit")
    demand(result.certificate_sha256 == sha256(audited.encode()).hexdigest(), "Source mismatch")
    return dict(status=result.status, certificate=result.certificate_sha256,
                lean=subprocess.check_output([find_lean_binary(), "--version"], text=True).strip(),
                lock=result.lock_sha256, inherited=len(old), dependencies=new)


def joined(bits, seed):
    """Combine independently renamed blocks at successive binary forks."""
    rng = Random(seed)
    rows = list(instrument((LOW, HIGH)[bits[0]], rng.randrange(1 << 30)))
    for i, flag in enumerate(bits[1:], 1):
        sub = instrument((LOW, HIGH)[flag], rng.randrange(1 << 30))
        bridge = bytes([8+i])
        rows = [row+bridge*24 for row in rows]+[bridge*(24*i)+row for row in sub]
    rng.shuffle(rows)
    return tuple(rows)


def inspect(matrix, bits):
    columns = list(zip(*matrix))
    counts = [Counter(c) for c in columns]
    public = [tuple(sorted(c.values())) for c in counts]
    local = [tuple(v for v in row if v < 48) for row in public]
    votes = [set() for _ in bits]
    tests = Counter()
    for i, col in enumerate(columns):
        p = i//24
        for t, value in enumerate(col):
            if counts[i][value] != 1:
                continue
            for j, other in enumerate(columns):
                if i == j:
                    continue
                q = j//24
                size = counts[j][other[t]]
                if p != q:
                    demand(size == (48 if p > q else 48*q), "Cross-block information leak")
                    tests["outside"] += 1
                elif local[i] == SOURCE and local[j] == RECEIVER:
                    votes[p].add(int(size <= 6))
                    tests["readout"] += 1
                else:
                    tests["other_local"] += 1
    demand(sum(tests.values()) == 2*len(columns)*(len(columns)-1), "Partial coverage")
    demand(tests["readout"] == 16*len(bits) and votes == [{b} for b in bits], "Wrong local result")
    price = 80*len(bits)+sum(next(iter(s)) for s in votes)
    actual = recover(matrix)
    demand(price == 3*len(columns)+len(actual.extras), "Wrong minimum")
    # Block addresses are supplied even to the adversary. Public profiles
    # agree separately per block under a suitable pairing of instrument names.
    return tuple(tuple(sorted(public[k:k+24])) for k in range(0, len(public), 24)), tests, price


def check_assembly():
    rig = Bench(11051000)
    stats = {}
    for m in range(1, 6):
        common, totals, prices = None, Counter(), Counter()
        for j, bits in enumerate(product((0, 1), repeat=m)):
            rows = rig.store(joined(bits, 11052000+100*m+j))
            cards, checks, price = inspect(rows, bits)
            if common is None:
                common = cards
            demand(cards == common and price == 80*m+sum(bits), "Delayed leak")
            totals.update(checks)
            prices[price] += 1
        stats[m] = dict(prices=prices, checks=totals)
    return stats, pop.receipt(rig.tape)


def combined():
    # Check both costs, for all actual bit outcomes and all coexisting shapes.
    before = json.loads((HERE/"holdout.json").read_bytes())
    previous = json.loads((HERE/"relay.json").read_bytes())
    costs = before["depths"] | previous["primary"]["depths"] | previous["secondary"]["depths"]
    catalog, _ = design(7)
    demand(sha256(json.dumps(catalog, separators=(",", ":")).encode()).hexdigest()
           == previous["seven"]["plan_sha256"], "Plan changed")
    mixed, tally = [], Counter()
    for j, (group, ((q, rest),)) in enumerate(catalog):
        cards, _, _ = observe(instrument(group[0], 11100000+j))
        demand(candidates(cards) == group, "Lost a candidate")
        if len({t.count("+..") for t in group}) > 1:
            mixed.append(dict(group=group, price=[(3*t.count(".")+t.count("+.."), costs[t])
                                                   for t in group], question=q))
        for bit in ([False, True] if q else [False]):
            def call(a, b, yes):
                demand(q and q[:3] == (a, b, yes), "Wrong probe")
                return bit
            possible = resolve(cards, call)
            expected = tuple(t for t, mask in zip(group, q[-1]) if mask & (1 << bit)) if q else group
            demand(possible == expected, "Mismatched live reply")
            if len(possible) > 1:
                demand(len({(t.count("+.."), costs[t]) for t in possible}) == 1, "Ambiguous costs")
                tally["ambiguous_outcomes"] += 1
            tally["possible_outcomes"] += 1
        tally["pairs"] += len(rest)
    demand([r["group"][0].count(".") for r in mixed] == [24, 25], "Stock comparison")
    demand({LOW, HIGH} <= set(mixed[0]["group"]), "Missing block witnesses")
    return mixed, tally


def evaluate():
    files = sources()
    formal = audit()
    print("Lean", formal["status"], len(formal["dependencies"]), flush=True)
    stats, tape = check_assembly()
    print("Composed panels", stats, flush=True)
    mixed, totals = combined()
    demand(sources() == files, "Mutation during replay")
    cards, a = possibilities(LOW)
    other, b = possibilities(HIGH)
    demand(cards == other and a[SOURCE, RECEIVER] == {24} and b[SOURCE, RECEIVER] == {4, 6},
           "Block mismatch")
    return dict(sources=files, lean=formal, assembly=stats, tape=tape, mixed_stock=mixed,
                combined=totals, cards=cards, source=SOURCE, receiver=RECEIVER)


if __name__ == "__main__":
    options = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"blocks.json"), options.write)
    print("Remaining", result["combined"])
