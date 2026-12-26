"""Score sealed replies against direct lattice enumeration and CatOS.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: frozen bank, released coefficients, locked predictions.
VERIFICATION INPUTS: scoring key, raw form enumeration, CatOS rectangular builder.
"""
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt, log
from compile_bank import HERE,emit
from reader import decide, program_from
import sys
import json
sys.path[:0] = [str(HERE.parent/s) for s in ["conductor","epstein"]]
from bank import forms
from panel import catos
from flint import fmpz_mat


def check(ok):
    if not ok:
        raise ValueError("failed signal control")


def load(name):
    return json.loads((HERE/(name+".json")).read_text())


@lru_cache(None)
def direct(form, top):
    a,b,c = form
    d = 4*a*c-b*b
    counts = Counter()
    for y in range(0,1+isqrt(4*a*top//d)):
        width = 1+isqrt(top//a)+abs(b*y)//(2*a)
        for x in range(-width if y else 1,width+1):
            n = a*x*x + b*x*y + c*y*y
            if n <= top:
                counts[n] += 1
    return counts


def dimension(d):
    fs = forms(d)
    a = direct(fs[0],128)
    mat = [[a[n]-direct(f,128)[n] for n in range(1,129)] for f in fs[1:]]
    return dict(d=d, folded_differences=len(mat), rank128=fmpz_mat(mat).rank())


def grade():
    rows = load("bank")["rows"]
    key, packets, pred = map(load,("key","observed","predictions"))
    labels = key["labels"]
    check(len(packets)==len(labels)==len(pred)==8)
    row = {r["d"]:r for r in rows}
    program = program_from(rows)
    allp = sorted({p for r in rows for p in r["code"]})
    # Only the raw Epstein builder uses the expanded range. It needs
    # the size, not the small constructor's built-in reference catalogue.
    oracle = catos(127)
    oracle.size = max(allp)+1
    checked = {}
    for d in sorted({d for pair in key["pairs"] for d in pair}):
        check(d%8 == 7)
        lam = oracle._build_epstein(d)[0]
        direct0 = direct(forms(d)[0],max(allp))
        check(all(abs(lam[p]/log(p)-direct0[p]) < 1e-9 for p in allp))
        checked[str(d)] = sum(direct0[p] > 0 for p in allp)

    def response(d,i):
        a,b = [direct(forms(d)[j],max(allp)) for j in (0,i)]
        return {p:a[p]-b[p] for p in allp}

    scores = []
    for meta,raw,call in zip(labels,packets,pred):
        t,u = meta["target"],meta["donor"]
        w = Q(meta["weight"])
        a,b = response(t,-1),response(u,meta["alternate"])
        v = {p:(1-w)*a[p]+w*b[p] for p in allp}
        check({str(p):str(y) for p,y in v.items() if y} == raw)
        check(decide(program,v.__getitem__) == call)
        expected = t if t==u else "mixed"
        check(call["verdict"] == expected)
        cert = row[t]["code"]
        winners = [d for d,seq,ok in program if ok and all(v[p]==2 for p in seq)]
        check(winners == ([t] if t==u else []))
        dif = [2-v[p] for p in cert]
        off = w if u!=t else Q(0)
        s = sum(dif)
        check(2*off <= s <= 4*len(cert)*off)
        check(dif[0]==0 and (meta["case"] != "same" or a!=b))
        precision = {}
        for bits in (53,384):
            unit = 2**bits
            rounded = {p:round(y*unit) for p,y in v.items()}
            possible = [d for d,seq,_ in program if all(rounded[p]==2*unit for p in seq)]
            check(all(abs(unit*v[p]-rounded[p])<=Q(1,2) for p in v))
            precision[str(bits)] = dict(compatible=possible,
                identical_to_target=all(rounded[p]==unit*a[p] for p in allp))
        scores.append(dict(target=t, donor=u, case=meta["case"], expected=expected,
                           queried=call["queried"], largest=call["max_address"],
                           first_drop=next((j+1 for j,x in enumerate(dif) if x),None),
                           donor_replies=[b[p] for p in cert],
                           score=str(s), precision=precision))
    return dict(results=scores, catos_nonzero=checked, catos_checks=len(checked)*len(allp),
                direct_replies=len(packets)*len(allp),
                ranks=[dimension(t) for t,u in key["pairs"]])


if __name__=="__main__":
    data = grade()
    emit("audit",data)
    print(data["ranks"],data["catos_checks"])
    for item in data["results"]:
        if item["case"]=="tiny":
            print(item["target"],item["donor_replies"],item["precision"])
