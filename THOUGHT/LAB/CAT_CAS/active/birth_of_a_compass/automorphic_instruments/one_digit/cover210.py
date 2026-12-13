"""Check a common measurement budget and ask what one bit about length buys across both panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cover210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
from math import sqrt

import band208
import digitbase
from band210 import check, finish, options, pins, require
from choose210 import LENGTHS, products, distance
from game210 import K, SITES, mask, read_lower
from gas_refine208 import inputs
from gas_gap208 import CUTS, NAMES
from menu210 import matrix
from prove210 import balanced, le
from verify188 import kernel
from witness210 import trial

SRC = ("cover210.py", "support210.py", "gas_refine208.py", "witness210.py", "prove210.py",
       "verify188.py", "choose210.py", "game210.py", "menu210.py", "gas_boxes208.py",
       "gas_gap208.py", "gas196.py", "support.json", "witnesses.json", "choices.json",
       "gas_gap.json", "decisions.json", "menu.json")
OLDER = ("refined", "gas_gap", "sites", *NAMES)
PAIR1, PAIR2, TRIPLE = (5, 6), (4, 5), (4, 5, 6)


def old_points():
    rows = [band208.check(k+".json") for k in ("eleven", "predictions", "extension", "four", "fifth")]
    for packet, wave, ext, four, fifth in zip(rows[0]["packets"], rows[1]["rows"]["fixed"],
                                              *(d["rows"] for d in rows[2:]), strict=True):
        p = products(packet, ext, four, fifth)
        yield [[distance(p[k][j], w) for k in LENGTHS] for j, w in enumerate(wave["ratios"])]


def panels():
    old = band208.check("gas_gap.json")
    new = check("gas_gap.json")
    require(old["sites"] == new["sites"] and old["tests"]["references"], "Old evidence")
    for rec, pred in zip(old["rows"], old_points(), strict=True):
        yield 208, rec["index"], read_lower(rec, LENGTHS), pred
    for rec, cert, p in zip(new["rows"], check("support.json")["rows"], check("choices.json")["rows"], strict=True):
        require(rec["index"] == cert["index"] and cert["valid"] == (rec["index"] != 17), "Reordered cases")
        if cert["valid"]:
            lower = read_lower(rec, LENGTHS)
            for ch in cert["changes"]:
                j, k = ch["j"], LENGTHS.index(ch["last"])
                v = Q(ch["floor"]**2*10**10, ch["norm2"]*ch["denominator2"])
                require(v == Q(ch["score"]) and v >= 1 > lower[j][k] == Q(ch["initial"]), "Changed bound")
                lower[j][k] = v
            yield 210, rec["index"], lower, matrix(p)


def advice(lower, pred, code):
    # Bits mark lengths, shortest first. Fix the longest in group zero
    # so each of the seven unordered bipartitions occurs exactly once.
    calls = []
    for bit in (0, 1):
        lengths = [k for k in K if ((code >> k) & 1) == bit]
        if not lengths:
            continue
        j = max(SITES, key=lambda h: min(pred[h][k] for k in lengths))
        score = min(lower[j][k] for k in lengths)
        oracle = max(min(lower[h][k] for k in lengths) for h in SITES)
        calls.append(dict(read=j, group=lengths, bound=str(score), best=str(oracle)))
    return dict(calls=calls, blind=all(Q(c["bound"]) >= 1 for c in calls),
                best=all(Q(c["best"]) >= 1 for c in calls))


def counterexamples():
    # The recent panel defeats every fixed pair except 20 and 50.
    # One older state suffices to defeat that remaining pair.
    rows = {r["index"]: r for r in check("witnesses.json")["rows"] if r["reference_ok"]}
    bank = {tuple(v["sites"]): v for v in check("support.json")["pairs"]}
    older = next(t["example"] for t in band208.check("refined.json")["competitors"]
                 if tuple(t["pair"]) == PAIR2)
    i = older["index"]
    ref = next(r["ratios"] for r in band208.check("direct.json")["forms"] if r["index"] == i)
    boxes = inputs()[i][0]
    for pair in combinations(SITES, 2):
        if pair == PAIR2:
            require(not bank[pair]["failures"] and i == 7, "Older witness")
            # Move any endpoint a tick inward so the original unrounded interval contains it.
            w = [min(max(a+1, v), b-1) for (a, b), v in zip(boxes, older["points"], strict=True)]
            require(len(w) == CUTS[LENGTHS.index(older["last"])], "Product length")
            direct = trial(w, boxes, ref)[1]
            yield dict(band=208, index=i, sites=pair, last=older["last"], weights=w,
                       scores=[str(direct[j]) for j in pair])
        else:
            f = bank[pair]["direct"][0]
            t = rows[f["index"]]["attempts"][LENGTHS.index(f["last"])][f["tag"]]
            yield dict(band=210, index=f["index"], sites=pair, last=f["last"], tag=f["tag"],
                       scores=[t["direct"][j] for j in pair])


def proof(groups):
    source = ["import Std", "set_option autoImplicit false", "set_option maxRecDepth 4096",
              "set_option maxHeartbeats 2000000", "set_option synthInstance.maxSize 4096", "namespace Cover"]
    for name, clauses in groups.items():
        source.extend(["theorem "+name+" :", "  "+balanced(clauses)+" := by",
                       "-- BEGIN_PROOF:"+name, "  decide", "-- END_PROOF:"+name])
    source += ["end Cover", *("#print axioms Cover."+k for k in groups)]
    body = "\n".join(source)+"\n"
    out = kernel(body)
    require(out.compiler_output.splitlines() == [
        f"'Cover.{name}' does not depend on any axioms" for name in groups], "Unverified comparison")
    return dict(status=out.status, sha256=out.certificate_sha256, lock=out.lock_sha256,
                exact_source=sha256(body.encode()).hexdigest(), axioms=[], counts={k: len(v) for k,v in groups.items()})


def run(write):
    src = dict(pins(*SRC), **digitbase.pins(*("t208_"+k+".json" for k in OLDER)))
    rows, groups = [], dict(earlier=[], later=[], rivals=[], single=[])
    menu = check("menu.json")["winners"]
    require(tuple(menu["2"]["all"]["menu"]) == PAIR2 and tuple(menu["3"]["all"]["menu"]) == TRIPLE,
            "Changed design")
    for band, i, lower, pred in panels():
        pair = PAIR1 if band == 208 else PAIR2
        selected = [max(pair, key=lambda j: lower[j][k]) for k in K]
        best = [lower[j][k] for k, j in enumerate(selected)]
        require(all(mask(lower, pair)) and set(pair) <= set(TRIPLE), "Uncovered prefix")
        key = "earlier" if band == 208 else "later"
        groups[key].extend(le(Q(1), b) for b in best)
        rows.append(dict(band=band, index=i, selected=selected, bounds=list(map(str, best)),
                         advice=[advice(lower, pred, c) for c in range(8)]))
    require(len(rows) == len({(r["band"], r["index"]) for r in rows}) == 64, "Usable rows")
    counter = list(counterexamples())
    require(len(counter) == 21 and all(max(map(Q, e["scores"])) < 1 for e in counter), "Rival pair")
    groups["rivals"] = [le(Q(q), Q(1), True) for e in counter for q in e["scores"]]
    w = next(r for r in check("witnesses.json")["rows"] if r["index"] == 26)
    single = []
    for j in SITES:
        v, k, tag = min((Q(z["direct"][j]), k, tag) for k, bank in enumerate(w["attempts"])
                        for tag, z in bank.items())
        require(v < 1 and w["reference_ok"], "Single-site witness")
        groups["single"].append(le(v, Q(1), True))
        single.append(dict(j=j, last=LENGTHS[k], tag=tag, score=str(v)))
    outcomes = []
    for code in range(8):
        item = dict(code=code, marked=[CUTS[k] for k in K if code >> k & 1])
        for mode in ("blind", "best"):
            item[mode] = [[r["band"],r["index"]] for r in rows if not r["advice"][code][mode]]
        outcomes.append(item)
    print("Minima", {b: min(sqrt(Q(v)) for r in rows if r["band"] == b for v in r["bounds"]) for b in (208,210)})
    print("Misses", [(c["marked"], c["blind"], c["best"]) for c in outcomes])
    cert = proof(groups)
    print("Checked", cert["counts"], cert["status"])
    finish("cover.json", src, write, rows=rows, pairs=counter, single=single, codes=outcomes, lean=cert,
           scope="Retrospective, 33 earlier and 31 later usable comparisons. All 3 retries included, "
           "state 17 in the later band excluded. The kernel checks supplied integer comparisons. "
           "Advice means an external bit about the rival length, charged separately.")


if __name__ == "__main__":
    run(options(__doc__).write)
