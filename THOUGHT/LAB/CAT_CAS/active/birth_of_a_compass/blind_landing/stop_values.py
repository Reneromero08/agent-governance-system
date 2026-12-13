"""Price the stopping certificate and the two fixed training lengths on paired clocks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from collections import Counter
from fractions import Fraction

from landing_source import (BLOCK, FEE_SCALE, HOME, PANEL, check, rows, seal, source_hashes)
from score_landing import physical
from use_landing import DENOM, choose, oracle, realized
from stop_policy import COST, HORIZONS, TOP, WARM, implement

LOCK = {
    "followup.json": "c7060ac9ce68d203cb549885f3f8dd6d7514e06e71f49a3148852feb423659c2",
    "stops.jsonl": "2a7acdc0cac5059d46c86751769d262669cabda58c2d16578116da44f9a3547f",
}


def one():
    # With just one block only one kind of comparison was made.
    # A perfect disclosure of its entire matching or direction
    # dominates every possible transcript of that first block.
    x = oracle()
    upper = max(x["one"], x["two"])*DENOM-WARM
    check(0 < upper < COST < TOP < 2*COST, "One-deployment obstruction")
    return dict(matching=str(upper), block=COST, top=TOP, denominator=DENOM)


def collect():
    tables = {(p, h): Counter() for p in range(2*PANEL) for h in HORIZONS}
    observed = set()
    for entry in rows("stops.jsonl"):
        panel, slot = entry["panel"], entry["slot"]
        check((panel, slot) not in observed and 0 <= slot < 44, "Panel slot")
        observed.add((panel, slot))
        snapshots = {r["size"]: r["prediction"] for r in entry["records"]}
        plans = {t: choose(snapshots[t]) for t in (512, 2048)}
        chosen = {s["h"]: implement(s, snapshots[2048]) for s in entry["stops"]}
        graph = physical(panel, slot)
        reference = {t: realized(a, graph)[0]-WARM for t, a in plans.items()}
        for s in entry["stops"]:
            h, t = s["h"], s["size"]
            value = 0 if chosen[h] is None else realized(chosen[h], graph)[0]-WARM
            net = h*value-(t//BLOCK)*COST
            check(value <= TOP and t % BLOCK == 0, "Stopped value")
            row = dict(n=1, training=t, deployment=value, net=net,
                       certified=int(s["certified"]), skip=int(chosen[h] is None),
                       early=int(t < 2048), negative=int(net < 0), full=int(value == TOP))
            for k, v in reference.items():
                fixed = h*v-(k//BLOCK)*COST
                row["fixed"+str(k)] = fixed
                row["better"+str(k)] = int(net > fixed)
            tables[panel, h].update(row)
    return tables


def summarize(tables, start, h):
    parts = [tables[i, h] for i in range(start, start+PANEL)]
    z = Counter()
    for p in parts:
        check(p["n"] == 44, "Test coverage")
        z.update(p)
    n = z["n"]
    per_panel = [dict(net=r["net"], fixed512=r["fixed512"], fixed2048=r["fixed2048"],
                      pairs=r["training"]) for r in parts]
    return dict(horizon=h, panels=per_panel, totals=dict(z), mean_pairs=z["training"]/n,
                fully_priced={k: z[k]/(h*n*DENOM) for k in ("fixed512", "fixed2048", "net")})


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Forecast hashes")
    tables = collect()
    out = dict(hashes=source_hashes(HOME, [*LOCK, "stop_values.py"]), single=one(),
               original=[summarize(tables, 0, h) for h in HORIZONS],
               fresh=[summarize(tables, PANEL, h) for h in HORIZONS])
    for row in out["fresh"]:
        print("Fresh horizon", row["horizon"], row["mean_pairs"], row["fully_priced"], flush=True)
    seal("stopping.json", out, write)
    return out
