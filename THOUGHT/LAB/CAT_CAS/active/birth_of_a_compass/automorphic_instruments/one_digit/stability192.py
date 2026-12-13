"""Certify how much reported triples can move before any assigned edge is lost.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B stability192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import re

from band192 import check, options, require
from digitbase import HERE, pins, finish
from extra192 import check as extra
from append192 import joined
from forecast192 import signature
from nodes41 import decide
from rival import TICK, attempt, distance, exhaustive, reject, shift, stable
from verify188 import kernel


def compiler():
    k = kernel((HERE/"Rival.lean").read_text(encoding="utf-8"))
    m = re.fullmatch(r"'Rival.challenge' depends on axioms: \[(.*)\]", k.compiler_output.strip())
    require(m and set(m[1].split(", ")) <= {"propext", "Quot.sound", "Classical.choice"}, "Dependencies")
    return dict(status=k.status, sha256=k.certificate_sha256, lock_sha256=k.lock_sha256,
                dependencies=m[1].split(", "))


def ticks(row):
    return [round(x*TICK) for x in row]


def rerun(sides):
    return decide(*[[[x/TICK for x in item] for item in side] for side in sides])


def panel(read, arm):
    pred = read("predictions.json")
    a = [ticks(v["first_three"]) for v in read("waves.json")["forms"]]
    b = [ticks(signature(pred["outcomes"][j[arm]], arm)) for j in pred["ids"]]
    pairs = read("matches.json")["matches"][arm]
    if len(pairs["pairs"]) != len(a):
        return dict(complete=False)
    require(rerun([a, b]) == pairs and stable(a+b), "Baseline triples")
    gates, rivals = [], []
    for i, j in pairs["pairs"]:
        gates.append((*reject(a[i], b[j]), i, j))
        for side, (x, others, index) in enumerate(((a[i], b, j), (b[j], a, i))):
            for k, z in enumerate(others):
                if k != index:
                    rivals.append((*attempt(x, others[index], z), side, i, j, k))
    edge, u, v, i, j = min(gates)
    changed = [list(a), list(b)]
    changed[0][i], changed[1][j] = u, v
    require([i, j] not in rerun(changed)["pairs"], "Gate did not break")
    gate = dict(ticks=edge, pair=[i, j], ordered=stable([u, v]), points=[u, v])
    eps, coordinate, sign, side, i, j, k = min(rivals)
    target, partner = (j, i) if side else (i, j)
    changed = [list(a), list(b)]
    left, right = changed[side], changed[1-side]
    x, y, z = left[target], right[partner], right[k]
    u, v, w = shift(x, y, z, eps, coordinate, sign)
    left[target], right[partner], right[k] = u, v, w
    ordered = stable([u, v, w])
    require([i, j] not in rerun(changed)["pairs"], "Witness did not displace pair")
    rival = dict(ticks=eps, pair=[i, j], ordered=ordered, points=[u, v, w], side=side,
                 coordinate=coordinate, sign=sign, other=k, original=distance(x, z),
                 changed=distance(u, w), partner=distance(u, v))
    first = min(edge, eps)
    require((first == edge and gate["ordered"]) or (first == eps and ordered),
            "Unattained bound on ordered triples")
    return dict(complete=True, n=len(a), safe_ticks=first-1, first_break=first, gate=gate,
                rival=rival, competitions=len(rivals))


def close_pairs():
    waves = {f["index"]: ticks(f["first_three"]) for f in joined("waves.json")["forms"]}
    catalogue = {f["index"]: f for f in joined("catalogue.json")["forms"]}
    pairs = [tuple(t["added"]) for t in extra("catalogue.json")["regions"]]
    pairs.append(min(((i, j) for i in waves for j in waves if i < j),
                     key=lambda q: distance(waves[q[0]], waves[q[1]])))
    return [dict(indices=[i, j], r_gap=abs(catalogue[i]["r"]-catalogue[j]["r"]),
                 first_three_ticks=distance(waves[i], waves[j]),
                 x=waves[i], y=waves[j]) for i, j in pairs]


def run(write):
    src = pins("stability192.py", "Rival.lean", "rival.py", "verify188.py", "append192.py",
               "NEIGHBORS.md", "JOINT.md", "band192.py", "extra192.py", "forecast192.py",
               "../hidden_41/nodes41.py", "../spectral_170_178/guess170.py",
               "../spectral_150_160/ambiguity.py", "../hardening/strict_match.py",
               *(prefix+f+".json" for prefix in ("t192_", "x192_")
                 for f in ("catalogue", "waves", "predictions", "matches")))
    results = {}
    for name, access in (("primary", check), ("extended", joined)):
        results[name] = {}
        for arm in ("joint", "wide", "two", "refit"):
            data = panel(access, arm)
            results[name][arm] = data
            if data["complete"]:
                print(name, arm, data["first_break"], data["rival"]["ticks"], data["rival"]["ordered"])
    finish("stability.json", src, write, proof=compiler(), comparisons=exhaustive(),
           panels=results, examples=close_pairs(),
           scope="Integer perturbations of recorded triples. Independent of physical realizability.")


if __name__ == "__main__":
    run(options(__doc__).write)
