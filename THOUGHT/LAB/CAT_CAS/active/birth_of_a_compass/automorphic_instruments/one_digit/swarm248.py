"""Replay the frozen observer teams against a separate finite oracle.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh swarm248.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""
from collections import Counter
from itertools import combinations, permutations, product
from random import Random

from blind247 import discover
from bound235 import load, pins
from grade247 import loaded, profiles
from inspect240 import columns
from join248 import merge
from learn246 import projected
from learn247 import sample, sockets
from peel227 import digest, encoded, mode, need, save
from screen242 import source
from select248 import FAMILIES, INPUTS, PLAN, WIDTH
from train245 import CUT

SOURCES = (*INPUTS, PLAN, "swarm248.py", "grade247.json", "grade247.py",
           "learned247.json", "pool247.json", "rewire247.json", "learn247.py",
           "learn246.py", "blind247.py", "law246.py", "grade246.py", "inspect240.py",
           "gas242.json", "companion242.json", "screen242.py", "train245.py")
RESULT = "swarm248.json"
KINDS = FAMILIES[:-1]


def spare_sets(active):
    rest = sorted(set(range(WIDTH)) - set(active))
    return {"single": [(x,) for x in rest], "xor": list(combinations(rest, 2)),
            "ordered": list(permutations(rest, 2))}


def scripts(plan, active):
    # Bind anonymous slot numbers once, before answers. No semantic X/Y order.
    addresses = sorted(active) + sorted(set(range(WIDTH)) - set(active))
    def transport(m):
        return sum(1 << addr for j, addr in enumerate(addresses) if m >> j & 1)
    menu = [tuple(map(transport, block)) for block in plan["library"]]
    return {g: tuple(menu[i] for i in plan["teams"][g]["ids"]) for g in FAMILIES}


def panels():
    prior = load("grade247.json")
    need(pins(*prior["inputs"]) == prior["inputs"], "Grade inputs changed")
    gas, _ = source("mixed")
    counts = {}
    for tag in ("nominal", "stress"):
        data = columns(gas, (7,), tag == "stress")
        records = profiles(data)
        before = prior["tags"][tag]
        need(digest(encoded(records)) == before["records_sha256"], "Profile mismatch")
        for part in ("early", "mixed", "late", "all"):
            counts[tag + "_" + part] = Counter()
        for t, y in records:
            group = "early" if t[-1] < CUT else "late" if t[0] >= CUT else "mixed"
            counts[tag + "_" + group][y] += 1
            counts[tag + "_all"][y] += 1
        need(len(records) == before["evaluated"] and len(data[2]) == 152, "Wrong coverage")
    return counts


def activated(kind, coord):
    return coord in {"single": (1,), "xor": (1, 2), "ordered": (1,)}[kind]


def actual_reversal(table):
    # Exact truth via every covering edge in the relevant 4- or 5-cube.
    # Omitted spare axes leave the response unchanged on both ends.
    return any(ok and not table[i | (1 << j)] for i, ok in enumerate(table)
               for j in range(len(table).bit_length()-1))


def all_base_profiles():
    fs = [t for t in product((0, 1), repeat=8)
          if not t[0] and not actual_reversal(t)]
    need(len(fs) == 19, "Bad profile enumeration")
    return fs


def replay(team, bits, binding, row):
    # The controller knows only an opaque binding and a row identifier.
    # Each call groups answers from one instrument and one context.
    raw = []
    for i, group in enumerate(team):
        raw.append((binding, row, i, [(m, int(bits[3*i+j])) for j, m in enumerate(group)]))
    d = merge(WIDTH, raw)
    need(not d["local"] and d["paid"] == d["distinct"] == len(bits), "Bad allocation")
    all_readings = [p for *_, batch in raw for p in batch]
    need(d["presses"] == sum(m.bit_count() for m, _ in all_readings), "Uncharged press")
    one = merge(WIDTH, [(binding, row, 0, all_readings)])
    need(bool(one["local"]) == bool(d["witness"]), "Solo replay differs")
    if d["witness"]:
        a, b, x, y = d["witness"]
        need(x != y and a != b and a & b == a and (a, 1) in raw[x][-1]
             and (b, 0) in raw[y][-1], "Evidence not in paid log")
    return d["witness"]


def grade(team, kind, pos, spares, fs):
    # Project every actual query on the 14-address panel separately from the
    # selector's signature calculation. Each projection is fixed for one gate.
    masks = sum(team, ())
    coords = [tuple(projected(m, pos+list(g)) for m in masks) for g in spares]
    words = 1 << len(spares[0])
    results = Counter()
    counts = Counter()
    for row, f in enumerate(fs):
        need(not replay(team, tuple(f[m & 7] for m in coords[0]), "clean", row), "Clean alarm")
        for a, b in product((1, 2, 4), range(8)):
            if a == b:
                continue
            log = tuple(f[b] if x == a and activated(kind, r) else f[x]
                        for r in range(words) for x in range(8))
            truth = actual_reversal(log)
            # All spare placements have isomorphic full truth tables. Their
            # requested raw masks are different and must each be replayed.
            for j, js in enumerate(coords):
                binding = f"{kind}/{a}/{b}/{j}"
                seen = replay(team, tuple(log[c] for c in js), binding, row) is not None
                need(seen == truth, "Missing or spurious reversal")
                counts["cases"] += 1
                counts["affected"] += int(truth)
                if seen:
                    results[f] += 1
    counts["cases"] += len(fs)  # clean
    return results, dict(counts)


def prior_audit(team, data, pos):
    old = load("pool247.json")["families"]
    prior = load("rewire247.json")
    need(pins(*prior["inputs"]) == prior["inputs"], "Historical wiring changed")
    baseline = [row[0] for row in data]
    clean = discover(WIDTH, baseline, lambda i, m: data[i][projected(m, pos)])
    need(digest(encoded(clean["trace"])) == loaded()["worlds"]["clean"]["trace_sha256"],
         "Unmatched old transcript")
    tasks = {(i, m) for i, cleared in enumerate(baseline) if not cleared for m in sum(team, ())}
    paid = {(i, m) for i, m, _ in clean["trace"]}
    counts = Counter()
    for item in prior["wiring"]:
        if item is None:
            continue
        a, s, q = item
        def bit(i, m):
            code = projected(m, pos)
            return int(data[i][q if code == a and (m >> s) & 1 else code])
        need(all(bit(i, m) == v for i, m, v in clean["trace"]), "Changed old reply")
        for i, start in enumerate(baseline):
            if start:
                continue
            answers = tuple(bit(i, m) for m in sum(team, ()))
            seen = replay(team, answers, f"prior/{a}/{s}/{q}", i)
            truth = list(data[i])*2
            truth[8+a] = data[i][q]
            need(bool(seen) == actual_reversal(truth), "Historical miss")
            if seen:
                counts[f"{a}->{q}"] += 1
    need(all(counts[k] == v["reversing_rows"] for k, v in old.items()), "Prior drift")
    return dict(affected=sum(v["reversing_rows"] for v in old.values()),
                earlier=sum(v["rows_found_by_pool"] for v in old.values()), pooled=sum(counts.values()),
                fresh=len(tasks), reused=len(tasks & paid), additional=len(tasks - paid),
                original=len(paid), placements=len(prior["wiring"])-1)


def controls(team, pos, gates, kinds):
    # A three-question singleton block uses a common set of spares.
    # Shuffle membership independently per block, keeping its exact size.
    # No duplicates or free cache hits. Keep the fixed double blocks too.
    spares = sorted(set(range(WIDTH)) - set(pos))
    spare_mask = sum(1 << j for j in spares)
    groups = [block[0] & spare_mask for block in team if projected(block[0], pos).bit_count() == 1]
    need(0 in groups and spare_mask in groups, "Missing control endpoint")
    need(all(len(set(m & spare_mask for m in block)) == 1 for block in team), "Different spares")
    if "single" in kinds:
        need({projected(m, pos) for m in sum(team, ()) if m & spare_mask == spare_mask}
             >= {3, 5, 6}, "Missing upper controls")
    # Raw compression is exact here. A single gate fires at saturation.
    # For XOR/ordered, empty and saturated both give the original singleton.
    # When an intermediate group fires they bracket either sign of change.
    # Without a firing group every answer equals the clean table.
    def exposed(gs, kind):
        return sum(any(activated(kind, projected(m, list(g))) for m in gs)
                   for g in gates[kind])
    sizes = [g.bit_count() for g in groups]
    need(all(exposed(groups, k) == len(gates[k]) for k in kinds), "Uncovered gate")
    rng = Random(248)
    scores = {k: [] for k in kinds}
    for _ in range(128):
        shuffled = []
        for size in sizes:
            options = [sum(1 << x for x in chosen) for chosen in combinations(spares, size)]
            shuffled.append(rng.choice([m for m in options if m not in shuffled]))
        for kind in kinds:
            scores[kind].append(exposed(shuffled, kind))
    return {k: dict(gates=len(gates[k]), trials=len(v), total_seen=sum(v), minimum=min(v),
                    maximum=max(v), perfect=v.count(len(gates[k])), histogram=dict(Counter(v)))
            for k, v in scores.items()}


def pulse(team, pos):
    # Outside all three promises. A singleton succeeds only with one exact
    # nonempty spare subset. The clean function clears on the second action.
    spares = sorted(set(range(WIDTH)) - set(pos))
    baseline = tuple(int(m >> pos[1] & 1) for m in sum(team, ()))
    hits = 0
    first = None
    for pattern in range(1, 1 << len(spares)):
        bits = tuple(1 if projected(m, pos) == 1 and projected(m, spares) == pattern else y
                     for y, m in zip(baseline, sum(team, ())))
        if replay(team, bits, f"pulse/{pattern}", 0):
            hits += 1
        elif first is None:
            small = (1 << pos[0]) | sum(1 << a for j, a in enumerate(spares) if pattern >> j & 1)
            first = dict(pattern=pattern, clear=small, warning=small | (1 << pos[2]))
            need(bits == baseline, "Outside-family change observed but not reported")
    return dict(tested=(1 << len(spares))-1, witnessed=hits, first_invisible=first)


def run():
    plan = load(PLAN)
    need(plan["inputs"] == pins(*INPUTS), "Selection has changed")
    calibration = loaded()["worlds"]["clean"]
    teams = scripts(plan, calibration["actions"])
    data, layout, wave, tape = sample()
    pos = sockets(layout)[:3]
    need(sorted(pos) == calibration["actions"], "Original calibration binding broken")
    groups = panels()
    groups["calibration"] = Counter(r for r in data if not r[0])
    fs = all_base_profiles()
    need(all(set(c) <= set(fs) for c in groups.values()), "Unexpected response profile")
    base = {k: sum(c.values()) for k, c in groups.items()}
    sets = spare_sets(pos)
    results = {}
    for family, team in teams.items():
        kinds = KINDS if family == "union" else (family,)
        by_row = Counter()
        tests = {}
        for k in kinds:
            observed, tests[k] = grade(team, k, pos, sets[k], fs)
            by_row.update(observed)
        cases = 1 + 21*sum(len(sets[k]) for k in kinds)
        rows = {}
        for label, counts in groups.items():
            n = sum(counts[f] * by_row[f] for f in counts)
            rows[label] = dict(cases=cases*base[label], reversals=n, pooled=n, solo=n,
                               local=0, false_alarms=0)
        d = plan["teams"][family]
        need(d["questions"] == 3*len(team) and d["presses"] == sum(
            m.bit_count() for m in sum(team, ())), "Budget mismatch")
        results[family] = dict(teams=team, calls=d["questions"], presses=d["presses"],
                               wirings=cases, synthetic=tests, panels=rows,
                               scramble=controls(team, pos, sets, kinds))
        print(family, cases, "wirings,", rows["nominal_late"], flush=True)
    earlier = prior_audit(teams["single"], data, pos)
    stress = pulse(teams["union"], pos)
    print("Old panel", earlier, "exact subset", stress, flush=True)
    return dict(inputs=pins(*SOURCES), wave=wave, tape=tape, warnings=base,
                known_addresses=calibration["actions"], prior_calibration=calibration["questions"],
                families=results, historical=earlier, pulse=stress)


if __name__ == "__main__":
    write = mode()
    save(RESULT, encoded(run()), write)
