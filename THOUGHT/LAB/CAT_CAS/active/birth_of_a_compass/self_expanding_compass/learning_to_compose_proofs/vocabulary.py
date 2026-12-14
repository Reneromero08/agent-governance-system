"""Diagnose a first-query failure without touching the scored parameters.

FRAME: calibration
CONSTRUCTION INPUTS: practice vocabulary, fixed attention and three ordinal encodings
VERIFICATION INPUTS: future projections, independent verification and anonymous counterexamples
CARRIER: catalytic_tape
REPRO: python -B vocabulary.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws

Post-hoc intervention, separate holdout. Use panels 200..231. Compare
the unchanged net, replacing every new ordinal with the largest observed
in practice, and hiding all nonzero distinctions. Include shortest-first.
Keep the original order within ties and the original request limits.
"""
from collections import Counter
import sys
from relations import need
from unseen import make, independent
from payoff import (torch, practice, pool, anonymous, batch, response, LIMITS,
                    NAMES, ident, unseal, seal, source)
from payoff_eval import PIN, query, reopen

SCORED = "68b585036087ba00dbe2c1a685b00284daf6a2aff9fb5f9e4d0576d284078a49"
ARMS = ("raw", "cap", "binary", "sparse")


def verify_previous(code):
    old = unseal("allocation.holo", SCORED)
    need(old["training"]==PIN and old["sources"]==source(*old["sources"]), "scores")
    for name, trials in old["panels"].items():
        for record in trials:
            p = make(name, record["index"])
            rows = pool(p.offers, p.q, code)
            need(ident(rows)==record["pool"], "offer drift")
            if name=="graph":
                j, tag, _ = record["arms"]["reward"]["log"][0]
                need(sum(map(bool, rows[j]))==8 and tag is None, "first reply")
            for a, b in record["example"]:
                need(anonymous(a)==anonymous(b) and tuple(a) in rows and tuple(b) in rows,
                     "not an alias")
                need(independent(name,a) is None and independent(name,b) is not None,
                     "not a conflict")


@torch.no_grad()
def trial(net, name, index, code, cap):
    p = make(name, index)
    rows = pool(p.offers, p.q, code)
    keys = [anonymous(row) for row in rows]
    widths = [sum(map(bool, row)) for row in rows]
    orders = {}
    for arm, top in (("raw", None), ("cap", cap), ("binary", 1)):
        view = keys if top is None else [tuple(min(x, top) for x in key) for key in keys]
        unique = list(dict.fromkeys(view))
        scores = response(net, batch(unique))
        need(bool(torch.isfinite(scores).all()), "score")
        table = dict(zip(unique, scores.tolist(), strict=True))
        orders[arm] = sorted(range(len(rows)), key=lambda i:-round(table[view[i]], 10))
    orders["sparse"] = sorted(range(len(rows)), key=widths.__getitem__)
    logs = {a: query(rows, order, p.key, p.cert) for a, order in orders.items()}
    arms = {}
    for arm, log in logs.items():
        need(all(independent(name, rows[i])==tag for i, tag, _ in log), "certificate")
        grades = [p.bill({v for _, v, _ in log[:n] if v is not None}) for n in LIMITS]
        arms[arm] = dict(first=widths[log[0][0]], grades=grades, transcript=ident(log),
                         checked=len(log), additions=sum(c for _, _, c in log))
    return dict(index=index, pool=ident(rows), arms=arms)


def summary(trials):
    result = {}
    for arm in ARMS:
        seq = [trial["arms"][arm] for trial in trials]
        grades = list(map(sum, zip(*(r["grades"] for r in seq), strict=True)))
        gap = [sum(r["grades"])-sum(t["arms"]["raw"]["grades"])
               for r, t in zip(seq, trials, strict=True)]
        result[arm] = dict(grades=grades, total=sum(grades),
            first=dict(Counter(str(r["first"]) for r in seq)),
            wins=sum(d>0 for d in gap), ties=gap.count(0), losses=sum(d<0 for d in gap),
            checks=sum(r["checked"] for r in seq), additions=sum(r["additions"] for r in seq))
        print(arm, *result[arm].values(), flush=True)
    return result


def run(mode):
    need(mode in ("check", "record"), "record or check")
    code, models, _ = reopen()
    verify_previous(code)
    practice_data = practice(code)
    need(ident(practice_data)==unseal("payoff.holo", PIN)["data"], "practice changed")
    cap = max(max(row) for row, _ in practice_data)
    print("observed ordinal maximum", cap, flush=True)
    results, cases = {}, {}
    for name in NAMES:
        print(name, flush=True)
        cases[name] = [trial(models["reward"], name, i, code, cap) for i in range(200,232)]
        results[name] = summary(cases[name])
    print("overall", flush=True)
    results["all"] = summary([r for panels in cases.values() for r in panels])
    seal("vocabulary.holo", mode, dict(training=PIN, previous=SCORED, sources=source("vocabulary.py"),
         maximum=cap, results=results, panels=cases))


if __name__=="__main__":
    run(sys.argv[1])
