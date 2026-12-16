"""Read the sealed data, reconstruct absolute responses and compare the old search.

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def packets():
    chain = []
    parent = None
    for name in ("study74","choices74","scores74"):
        raw = (HERE/(name+".holo")).read_bytes()
        data = json.loads(raw)["geometry"]["coordinates"]
        if parent:
            assert data["parent"]==parent
        parent = sha256(raw).hexdigest()
        assert (HERE/(name+".sha256")).read_text().strip()==parent
        chain.append(data)
    for f,h in chain[0]["inputs"]["here"].items():
        assert sha256((HERE/f).read_bytes()).hexdigest()==h
    return chain


def summary():
    study,choices,scores = packets()
    print("practice",study["report"],"register",choices["charges"])
    rows = [(x,y) for x,y in zip(choices["rows"],scores["rows"],strict=True) if y["initial"]]
    print("total, failing, absolute events",len(scores["rows"]),len(rows),
          sum(y["events"] for y in scores["rows"]))
    print("sizes",Counter(x["key"][0] for x,y in rows),"slates",Counter(len(x["ids"]) for x,y in rows))
    print("max eliminations if all plans rejected",sum((y["tables"]-1)*y["plans"] for x,y in rows))
    fixed = {k for k in rows[0][0]["choice"] if k!="learned"}
    print("different outcomes",sum(y["modes"]["shared"]["out"]!=y["modes"]["split"]["out"]
                                  for x,y in rows))
    for mode in ("shared","split"):
        value = Counter()
        counts = {k:Counter() for k in scores["arms"]}
        result = Counter()
        details = []
        for x,y in rows:
            a = y["modes"][mode]
            ans = a["out"]
            result["plain"] += a["plain"]
            result["exhausted" if not ans else ("both" if all(ans) else
                   "rewire" if ans[0]==0 else "retable")] += 1
            if a["stale"]!=ans:
                assert ans is not None and (a["stale"] is None or a["stale"]>ans)
                result["later" if a["stale"] else "missed"] += 1
            result["changed_memory"] += int(len(set(a["keep"]))>1)
            rewards = {k:a["values"][i] for k,i in x["choice"].items()}
            rewards["hindsight"] = max(a["values"])
            value.update(rewards)
            work = {}
            for arm,row in zip(scores["arms"],a["counts"],strict=True):
                costs = dict(zip(scores["fields"],row,strict=True))
                work[arm] = costs["tests"]
                peak = costs.pop("peak")
                counts[arm].update(costs)
                counts[arm]["peak"] = max(counts[arm]["peak"],peak)
                counts[arm]["in_two"] += int(bool(ans) and costs["tests"]<=2)
                counts[arm]["weighted"] += costs["tests"]*y["pairs"]*6+costs["contacts"]
            details.append((x,rewards,work))
        print(mode,dict(result),"rejected",value)
        for arm,c in counts.items():
            print(arm,*(c[f] for f in (*scores["fields"],"in_two","weighted")))
        for name in sorted(fixed):
            d = [r["learned"]-r[name] for x,r,w in details]
            t = [w[name]-w["learned"] for x,r,w in details]
            print("vs",name,"selection + - net",sum(i>0 for i in d),sum(i<0 for i in d),sum(d),
                  "work + - net",sum(i>0 for i in t),sum(i<0 for i in t),sum(t))
        best = max(sorted(fixed),key=value.get)
        print("strict wins",value["learned"]>value[best],
              counts["learned"]["tests"]<min(counts[k]["tests"] for k in fixed|{"local6"}))
        for q in sorted({x["key"][0] for x,y in rows}):
            print("net over",best,q,sum(r["learned"]-r[best] for x,r,w in details if x["key"][0]==q))
    return rows

def direct(rows,weights):
    from panel74 import Panel,SEED,stamp
    from reuse73 import search
    from rank74 import select,FIXED
    from audit73 import PARENT
    stat = Counter()
    for x,y in rows:
        P = Panel(tuple(x["key"]),SEED,PARENT,9)
        assert stamp(P.u.world)==x["public"]
        U = P.u
        q = P.q
        task = U.world["task"]
        u,g,z = U.world["device"]
        prefs = dict(FIXED,learned=weights)
        assert x["choice"]=={name:select([x["features"]],w)[0] for name,w in prefs.items()}
        for op in ("local","carry"):
            tests,profiles,cost,out = search(U,P.tables,op)
            a = y["modes"]["shared"]
            if out:
                j,k = a["out"]
                assert out==[j,list(P.wires[k])]
            else:
                assert not a["out"]
            stat["old"] += 1

        # Each bit in a direct profile records an actual contact which
        # separates the absolute readings. Count the six chosen bits per
        # wiring independently of the bit slicing or congruences in Cuts.
        wirebits = [sum(1<<i for i in w) for w in P.wires]

        @lru_cache(None)
        def excluded(need,det):
            return sum(1<<k for k,w in enumerate(wirebits) if (w&det).bit_count()<need)

        for ix,fam in enumerate(x["ids"]):
            a,_,b,_ = U.absolute(fam*q)
            xa,xb = task["x"][a],task["x"][b]

            def address(row,i,j,k):
                return task["t"][(row[i]*q+row[j])*q+row[k]]

            addresses = [(flag,address(xa,i,j,k),address(xb,i,j,k)) for flag,i,j,k in U.bank]
            for mode in ("shared","split"):
                reward = 0
                for j,pi in enumerate(P.tables):
                    mask = 0
                    peak = 0
                    for r in range(q):
                        aa,d,bb,e = U.absolute(fam*q+r)
                        assert aa==a and bb==b
                        need = 3-sum((l+d)%q!=(h+e)%q for l,h in zip(xa,xb,strict=True))
                        det = 0
                        for s,(flag,l,h) in enumerate(addresses):
                            if flag:
                                c = P.offsets[j][s%2 if mode=="split" else 0]
                                left = z[pi[l]]+g[l]*(l+d+c)
                                right = z[pi[h]]+g[h]*(h+e+c)
                            else:
                                left,right = l+d,h+e
                            if left%q!=right%q:
                                det |= 1<<s
                        cut = excluded(need,det)
                        peak = max(peak,cut.bit_count())
                        mask |= cut
                        stat["absolute_phases"] += 1
                    val = mask.bit_count()
                    if not j:
                        assert (val,peak)==(x["features"][ix][0],x["features"][ix][-1])
                    else:
                        assert val>=x["features"][ix][2]
                        reward += val
                assert reward==y["modes"][mode]["values"][ix]
                stat["first_rewards"] += 1
        excluded.cache_clear()
        P.close()
    print("external replay",dict(stat))


if __name__=="__main__":
    assert sys.argv[1:] in ([],["--direct"])
    results = summary()
    if sys.argv[1:]:
        direct(results,packets()[0]["report"]["weights"])
