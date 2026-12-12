"""Exploratory count of single sites separating the stored rule from all fresh alternatives.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B diagnostic.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 recognizing a returning geometry after loss of trust
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
import json

from slot import HERE, apply_rule, digest, encode, seal


def diagnostic(write=False):
    # The scorer knows where to start the compatibility list. The observer
    # in the registered run never saw this list and did not choose its site.
    data = json.loads((HERE / "results.json").read_bytes())
    paid = list(map(json.loads, (HERE / "observations.jsonl").read_bytes().splitlines()))
    cases = []
    for s in data["streams"]:
        if not s["strict"]:
            continue
        h = s["recorded"]
        at = (s["s"]-1300)*96+s["fork"]
        stop = at+s["first"]
        possible = [k for k in range(96) if all(
            (apply_rule(k, x) >> q & 1) == answers[0] for x, q, answers in paid[at:stop])]
        if possible != s["event"]["left"] or h not in possible:
            raise ValueError("Different compatible set")
        x, q, _ = paid[stop]
        alternative = [apply_rule(k, x) ^ apply_rule(h, x) for k in possible if k != h]
        excluded = [sum(mask >> j & 1 for mask in alternative) for j in range(16)]
        sites = [j for j, n in enumerate(excluded) if n == len(alternative)]
        cases.append(dict(s=s["s"], possible=possible, sites=sites, q=q, eliminations=excluded[q]))
    out = dict(status="exploratory", eligible=len(cases), separable=sum(bool(r["sites"]) for r in cases),
               sampled=sum(r["q"] in r["sites"] for r in cases), none=sum(not r["eliminations"] for r in cases),
               cases=cases, sources={f: digest(HERE / f) for f in
                                     ("results.json", "observations.jsonl", "slot.py", "diagnostic.py")})
    seal(HERE / "question_sites.json", encode(out), write)
    print("Available, sampled, eligible", out["separable"], out["sampled"], out["eligible"])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    diagnostic(parser.parse_args().write)
