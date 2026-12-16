"""Held-out scoring only. Test physical readings independently of the receiver.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous equality data, one aligned slice, local gate calibration and tiny labelled comparisons
VERIFICATION INPUTS: sealed wiring, concealed translations, original tables, absolute words and one output substitution
CARRIER: catalytic_tape
REPRO: python -B run75.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a reference frame and lift a reduced distance certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic transducers, supplied construction language and a reversible weight register
"""
from collections import defaultdict
from itertools import permutations
import numpy as np
from panels75 import Lab,stamp
from audit73 import compare


def truth(lab):
    # Exact physical offsets across motifs. This computation has no
    # anonymous column labels and never sees how their names were assigned.
    buckets = defaultdict(list)
    for j,col in enumerate(zip(*lab.x,strict=True)):
        buckets[tuple((v-col[0])%lab.q for v in col)].append(j)
    return sorted(buckets.values(),key=lambda s:(-len(s),s))


def absolute(lab,group,refs,checks):
    # Each of three coordinate blocks gets one raw reference site and
    # one revised contact. A distance <= 2 pair must agree on a block.
    q = lab.q
    t = np.arange(q)
    x = np.array(lab.x)
    original = (x[:,None,:]+t[None,:,None])%q
    width = lab.width
    readings = [np.broadcast_to(((original[:,:,j,None]+t)%q), (lab.m,q,q))
                for j in range(width)]
    for rev,s in [(True,s) for s in refs]+[(False,s) for s in checks]:
        a,b,c = (original[:,:,j] for j in s)
        arg = (a+np.asarray(lab.v)[(b-a)%q*q+(c-a)%q])%q
        val = (arg[:,:,None]+t)%q
        if rev:
            val = (np.asarray(lab.z)[arg][:,:,None]+np.asarray(lab.g)[arg][:,:,None]*val)%q
        readings.append(val)
    front = group[:3]+list(range(width,width+3))
    order = front+[i for i in range(len(readings)) if i not in front]
    words = np.stack([readings[j] for j in order],axis=-1).astype(np.uint8)
    raw = list(map(bytes,words.reshape(-1,len(readings))))
    return len(raw),len(compare(raw))


def reduced(lab,slot,checks):
    # Independently compare the full local projections, including
    # cancellations when two or more of their inputs differ.
    q = lab.q
    x = np.array(lab.x)
    norm = (x-x[:,slot,None])%q
    assert len({tuple(v) for v in norm})==len(x)
    z = np.array([[(lab.read(a,s)-a[slot])%q for s in checks] for a in lab.x])
    best = 3
    for i in range(len(norm)-1):
        d = np.count_nonzero(norm[i+1:]!=norm[i],axis=1)
        close = np.flatnonzero(d<3)
        if len(close):
            b = z[close+i+1]
            best = min(best,int((d[close]+np.count_nonzero(b!=z[i],axis=1)).min()))
    return best


def inspect(lab,plan):
    g,refs,triples,pick = [plan[k] for k in ("group","refs","triples","pick")]
    assert g in truth(lab) and len(g)==4
    assert len(refs)==3 and all(set(s)<=set(g) for s in refs)
    assert len({tuple(sorted(s)) for s in refs+triples})==len(refs+triples)
    assert all(len(s)==len(set(s))==3 for s in refs+triples)
    assert 3*len(triples)>=2*lab.n and 3*(len(triples)-1)<2*lab.n
    assert all(0<=i<lab.width for s in refs+triples for i in s)
    signatures = [frozenset(i for i,s in enumerate(triples) if j in s)
                  for j in range(lab.width) if j not in g]
    assert len(set(signatures))==lab.n and min(map(len,signatures))>=2
    ok = None not in pick
    if lab.kind in ("scale","unit"):
        assert ok
    if lab.kind=="blind":
        assert not ok
    out = dict(ok=ok,local=plan["local"],k=len(triples),
               reordered=sum(bool(i) for i in pick))
    out["fixed"] = reduced(lab,g[0],triples)
    if not ok:
        return out
    checks = [list(permutations(t))[i] for t,i in zip(triples,pick,strict=True)]
    out["distance"] = reduced(lab,g[0],checks)
    assert out["distance"]==3
    if lab.kind!="scale":
        out["words"],loss = absolute(lab,g,refs,checks)
        assert loss==0 and out["words"]==lab.m*lab.q**2
    return out


def score(record,seed,program):
    key = record["key"]
    lab = Lab(key,seed,program)
    q = lab.q
    assert all(len({(z+g*r)%q for z,g in zip(lab.z,lab.g)})==q for r in range(q))
    assert stamp(lab.turn())==record["rows"]
    groups = truth(lab)
    assert record["blocks"]==record["twin"]==groups
    assert [v["group"] for v in record["plans"]]==[g for g in groups if len(g)>=4]
    assert len(record["plans"])==1+int(key[3])
    assert record["paid"]==q+lab.m-1 and record["aligned"]==lab.m
    return dict(full=q*lab.m,rivals=[b==groups for b in record["rivals"]],
                words=lab.m*q*q,plans=[inspect(lab,v) for v in record["plans"]])
