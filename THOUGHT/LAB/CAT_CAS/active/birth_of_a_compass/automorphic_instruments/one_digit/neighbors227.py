"""Diagnose the new peak after grading by predicting off-diagonal prime contributions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh neighbors227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import json
from math import log, pi, sin

from peel227 import HERE, PACKETS, P, digest, encoded, mode, save


def coupling(p,q):
    def response(x):
        return (sin(80*pi*x)/(10560*sin(pi*x/132)))**6
    return (p/q)**1.4*(response(log(q/p))+response(log(q*p)))


def predict(values):
    return [sum(y*coupling(p,q) for q,y in zip(P,values,strict=True) if q!=p) for p in P]


def run(write):
    inputs = ("neighbors227.py","peel227.py","peel227.json","references227.json","compare227.json")
    src = {n:digest((HERE/n).read_bytes()) for n in inputs}
    pred,ref = [json.loads((HERE/k).read_bytes())["rows"] for k in inputs[2:4]]
    out = {}
    for case in ("clean","plus","minus"):
        entries = []
        for name in PACKETS:
            a = list(map(float,pred[name][case]["full"]))
            y = predict(a)
            for j,p in enumerate(P):
                truth = float(ref[name]["fine"][j])
                error = a[j]-truth
                q = max((q for q in P if q!=p),key=lambda q:coupling(p,q))
                single = a[P.index(q)]*coupling(p,q)
                entries.append(dict(name=name,p=p,q=q,before=error,largest=single,
                                    predicted=y[j],after=error-y[j],single=error-single))
        def peaks(rows):
            return {k:max(abs(row[k]) for row in rows) for k in ("before","single","after")}
        sub = [x for x in entries if x["p"]==109]
        out[case] = dict(at109=peaks(sub),all=peaks(entries),details=sub,
                         remaining=max(entries,key=lambda v:abs(v["after"])))
        print(case,out[case]["at109"],out[case]["all"],out[case]["remaining"]["p"])
    save("neighbors227.json",encoded(dict(inputs=src,diagnostic=out,
         scope="Post hoc, one subtraction of other recovered fundamentals. No new holdout.")),write)


if __name__=="__main__":
    run(mode())
