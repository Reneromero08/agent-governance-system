"""Test edge saturation and one recentering on archived local solutions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B boundary192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from decimal import Decimal as D
from fractions import Fraction as Q

from digitbase import check, finish, options, pins, require
from guardbase import check as legacy
from joint192 import hecke
from choose188 import INPUT, loan
from exchange188 import align
from grade188 import old
from window import fit_local

OLD = ("fits", "prefixes", "candidates", "labels")
BANDS = (("188", "", "base"), ("190", "t190_", "original"),
         ("192", "t192_", "original"), ("extra", "x192_", "original"))


def measure(x, r, w):
    limit = abs(D(str(r))-D(str(w["r"])))
    edge = limit >= D(".00999999")
    h = bool(hecke(w))
    d = w["defect"] > 1e-6
    update = None
    if edge and not h:
        y, receipt = loan(x)
        updated = fit_local(y, w["r"], 224, 8)
        update = dict(recentered=updated, receipt=receipt,
                      improves=updated["defect"] < w["defect"], interior=abs(updated["r"]-w["r"]) < .00999999)
    return dict(edge=edge, distance=str(limit), H=h, margin=bool(hecke(w, Q(1, 100))),
                D=d, update=update)


def inputs():
    panels = {}
    for name, prefix in [("184", ""), ("186", "t186_")]:
        packets = legacy(prefix+"prefixes.json")["packets"]
        fits = legacy(prefix+"fits.json")["rows"]
        if prefix:
            pairs = [(r["narrow"]["r"], r["wide"]) for r in fits]
        else:
            windows = legacy("windows.json")["rows"]
            pairs = [(r["r"], z["224_8"]) for r, z in zip(fits, windows, strict=True)]
        panels[name] = [(w, measure(x, a, w)) for x, (a, w) in zip(packets, pairs, strict=True)]
    for name, p, key in BANDS:
        packets = check(p+"public.json")["packets"]
        fits = [r[key] for r in check(p+"choices.json")["rows"]]
        panels[name] = [(a["wide"], measure([q/10**6 for q in x], a["narrow"]["r"], a["wide"]))
                        for x, a in zip(packets, fits, strict=True)]
    return panels


def targets():
    result = {}
    for name, p in [("184", ""), ("186", "t186_")]:
        result[name] = old.align(legacy(p+"candidates.json")["forms"], legacy(p+"labels.json")["forms"],
                                 legacy(p+"prefixes.json")["packets"])
    for name, p, _ in BANDS:
        forms = align(check(p+"catalogue.json")["forms"], check(p+"public.json")["packets"])
        result[name] = [dict(index=f["index"], values=[D(str(f["second"][j-1])) for j in (41,43,47)])
                        for f in forms]
    return result


def run(write):
    src = pins("boundary192.py", "joint192.py", "grade188.py", "exchange188.py",
               "../hidden_47/score.py", "../node_guard/windows.json",
               *(x for x in INPUT if not x.endswith(".json")),
               *("../node_guard/"+p+n+".json" for p in ("", "t186_") for n in OLD),
               *(p+n+".json" for _, p, _ in BANDS for n in ("catalogue", "choices", "public")))
    panels = inputs()
    truth = targets()
    rows = []
    for name, entries in panels.items():
        for (wide, info), t in zip(entries, truth[name], strict=True):
            def worst(w):
                return max(abs(D(str(y))-v) for y, v in zip(w["raw"], t["values"], strict=True))
            err = worst(wide)
            if info["update"]:
                new = worst(info["update"]["recentered"])
                info["update"].update(new_error=float(new), fixed=new <= D(".01"))
            rows.append(dict(band=name, index=t["index"], error=float(err), failed=err > D(".01"), **info))
    def stats(f):
        return dict(hit=sum(bool(f(q)) and q["failed"] for q in rows),
                    extra=sum(bool(f(q)) and not q["failed"] for q in rows),
                    miss=sum(not f(q) and q["failed"] for q in rows))
    summary = {k: stats(lambda q: q[k]) for k in ("H", "edge", "D", "margin")}
    summary.update(registered_rule=stats(lambda q: q["H"] or q["D"]),
                   alternative=stats(lambda q: q["H"] or q["edge"]),
                   buffered=stats(lambda q: q["margin"] or q["edge"]))
    print(len(rows), summary)
    print([(q["band"], q["index"], q["update"]["fixed"], q["update"]["interior"])
           for q in rows if q["update"]])
    finish("boundary.json", src, write, summary=summary, rows=rows,
           scope="Retrospective warnings for the local wide correction, before any full wide search.")


if __name__ == "__main__":
    run(options(__doc__).write)
