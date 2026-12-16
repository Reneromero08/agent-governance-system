"""Exhaustive decision check and physical scorer. Never consulted by the ranker.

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
from panel74 import Panel,stamp,GAINS,SEED
from orbits74 import Cuts
from blind74 import slate,observed,reward
from rank74 import NAMES
from search74 import ARMS,search,stale,enumerate_order
from audit73 import compare
from grade72 import histories
import numpy as np

FIELDS = ("tests","profiles","reps","contacts","proposals","peak","tables")


def physical(P,index,wire,mode,expected):
    # Recreate absolute 14-symbol words from the original, uncompressed
    # rows and the actual f, u and g. Shift only the revised channels.
    task = P.u.world["task"]
    u,g,z = P.u.world["device"]
    q = P.q
    pi = P.tables[index]
    f = [(z[j]-u[i])%q for i,j in enumerate(pi)]
    ids = P.wires[wire]
    actions = [P.u.bank[a] for a in ids]
    assert len({tuple(sorted(a[1:])) for a in actions})==6
    offsets = P.offsets[index]
    words = []
    for row in task["x"]:
        eq = []
        for s,(flag,a,b,c) in zip(ids,actions,strict=True):
            t = task["t"][(row[a]*q+row[b])*q+row[c]]
            if flag:
                h = offsets[0] if mode=="shared" else offsets[s%2]
                eq.append((u[t]+f[t]+g[t]*(t+h),g[t]))
            else:
                eq.append((t,1))
        for d in range(q):
            words.append([(x+d)%q for x in row]+[(a+b*d)%q for a,b in eq])
    bad = compare(list(map(bytes,words)))
    assert len(bad)==P.fail(index,mode,wire).bit_count()
    ok,total = histories(np.asarray(words,dtype=np.int64),q)
    assert ok==int(not bad)==int(expected)
    return total


def score(key,parent,rule,weights,entry,seed=SEED):
    P = Panel(key,seed,parent,rule)
    C = Cuts(P)
    assert entry["key"]==list(key) and entry["public"]==stamp(P.u.world)
    r = dict(initial=P.u.failed.bit_count(),events=physical(P,0,0,"shared",not P.u.failed),
             plans=len(P.wires),tables=len(P.tables),slots=len(P.members),pairs=P.u.n)
    if P.u.failed:
        ids = slate(P,C)
        assert ids==entry["ids"] and observed(C,ids)==entry["features"]
        vals = {}
        for mode in GAINS:
            data = {}
            for op in ARMS:
                a = search(P,C,mode,op,weights)
                if op in NAMES:
                    assert a["trace"][0]==ids[entry["choice"][op]]
                data[op] = a
            ans,n = enumerate_order(P,mode)
            assert all(v["out"]==ans for v in data.values())
            if ans:
                r["events"] += physical(P,*ans,mode,True)
            scores = reward(P,C,ids,mode)
            for feat,tot in zip(entry["features"],scores,strict=True):
                assert tot>=feat[2]*(len(P.tables)-1)
            counts = [[d["counts"][x] for x in FIELDS] for d in data.values()]
            vals[mode] = dict(out=ans,plain=n,stale=stale(P,C,mode),values=scores,
                              counts=counts,keep=data["learned"]["trace"])
        # A common change of phase origin preserves the whole family.
        if vals["shared"]["out"]:
            j,k = vals["shared"]["out"]
            assert P.u.losses(P.tables[j],P.wires[k])==0
        r["modes"] = vals
    P.close()
    C.close()
    return r
