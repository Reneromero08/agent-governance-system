"""Produce real partial-series differences at the public union of addresses.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: public probe menu and arithmetic of folded classes.
VERIFICATION INPUTS: none. Labels are written to a separate scoring key.
"""
from compile_bank import HERE, emit
from fractions import Fraction as Q
from random import Random
from functools import lru_cache
import json
import sys
sys.path.insert(0,str(HERE.parent/"conductor"))
from bank import prime, count, forms, mass


def choose(rows):
    eligible = [r for r in rows if not r["missing"] and r["d"]%8 == 7
                and prime(r["d"]) and len(forms(r["d"])) >= 2]
    pairs = [(r["d"],u["d"]) for r in eligible for u in eligible if r != u
             and count(forms(u["d"])[0], r["code"][0]) == 2]
    if not pairs:
        ids = [r["d"] for r in eligible]
        return [], [(ids[0],ids[1]),(ids[-2],ids[-1])]
    return pairs, [pairs[0],pairs[-1]]


def release(rows):
    addresses = sorted({p for r in rows for p in r["code"]})
    sharing, pairs = choose(rows)

    @lru_cache(None)
    def packet(d, index):
        a, b = forms(d)[0], forms(d)[index]
        return {p:x for p in addresses if (x:=count(a,p)-count(b,p))}

    signals = []
    for t,u in pairs:
        a = packet(t,-1)
        for label, d, i, w in [("single",t,-1,Q(0)), ("same",t,1,Q(1,2)),
                              ("half",u,-1,Q(1,2)), ("tiny",u,-1,Q(1,2**384))]:
            b = packet(d,i)
            data = {}
            for p in a.keys() | b.keys():
                y = (1-w)*a.get(p,0) + w*b.get(p,0)
                if y:
                    data[str(p)] = str(y)
            meta = dict(case=label, target=t, donor=d, weight=str(w),
                        alternate=i, classes=sum(map(mass,forms(t))),
                        dimension=len(forms(t))-1, two_different=a!=b)
            signals.append((meta,data))
    Random(1300384).shuffle(signals)
    key, observed = zip(*signals)
    return dict(shared_pairs=len(sharing), pairs=pairs, labels=key,
                generator_series=packet.cache_info().misses,
                addresses=len(addresses)), list(observed)


if __name__ == "__main__":
    key, observed = release(json.loads((HERE/"bank.json").read_text())["rows"])
    emit("observed",observed)
    emit("key",key)
    print(len(observed), "packets on", key["addresses"], "ordinary prime indices")
