"""Audit the two ordered histories and record each forced decision on the way.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
from math import prod
from collections import Counter

from history import (EDGES, HORIZON, HOME, POPS, check, read, seal, source_hashes, worlds)
from optimum import decision, locate, solve
from protection import LOCK


def details(s, prefix, e):
    t = len(prefix)
    row = Counter(prefix)
    m = tuple(sorted(row))
    c, p, _ = locate(m, [row[j] for j in m])
    payoff = s["tables"][t][c][:, p[e]]
    # Direct products along the literal prefix in the selected frame.
    # No cut ranks, double-edge exponents or incidence factors enter take.
    take, paths = 0, 0
    for w, value in zip(worlds(c), payoff):
        count = prod(len(POPS[w].intersection(EDGES[p[j]])) for j in prefix)
        take += count*int(value)
        paths += count*len(POPS[w].intersection(EDGES[p[e]]))
    row[e] += 1
    after = tuple(sorted(row))
    u, _, j = locate(after, [row[a] for a in after])
    keep = int(s["early"][t+1][u][j])
    check(decision(s, prefix, e) == (take >= keep), "Bellman choice")
    return dict(edge=e, survivors=len(worlds(after)), take=take, keep=keep,
                paths=paths*12**(HORIZON-t-1))


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Different inputs")
    observed = read("frequency.json")
    pair = observed["witness"]
    s = solve()
    check(s["digests"] == observed["policy_by_time"], "Different policy")
    records = {}
    for choice, case in pair["cases"].items():
        history = case["prefix"]+[pair["current"]]
        check(sorted(set(history[:-1])) == pair["previous"] and len(history) == pair["draw"],
              "Observable information differs")
        rows = [details(s, history[:i], e) for i, e in enumerate(history)]
        check(all(r["take"] < r["keep"] for r in rows[:-1]), "Earlier stop or tie")
        check(all(rows[-1][key] == case[key] for key in ("take", "keep", "paths")), "Wrong counts")
        check((rows[-1]["take"] > rows[-1]["keep"]) == (choice == "buy")
              and rows[-1]["take"] != rows[-1]["keep"], "No strict reversal")
        records[choice] = rows
    # If a compressed policy deviates earlier, at its first deviation
    # it incurs that node's joint regret. Otherwise it gives both
    # final nodes a common action. Each count is for one ordered prefix.
    lower = min(abs(r["take"]-r["keep"]) for rows in records.values() for r in rows)
    check(lower > 0, "No obstruction")
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "witness.py"]), records=records,
               lower_bound_on_lost_paths=lower)
    seal("witness.json", rec, write)
    return rec
