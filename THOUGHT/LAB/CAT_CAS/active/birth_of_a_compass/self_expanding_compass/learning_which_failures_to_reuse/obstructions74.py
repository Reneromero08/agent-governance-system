"""After scoring, look for proofs using the worlds in observed failure masks only.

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
from hashlib import sha256
from math import gcd
import json
import sys
from panel74 import HERE,SEED,Panel
from audit74 import packets


def obstruction(P,family):
    # Do not import Cuts. Read actual rows and clocks. The basis of
    # comparison is all uniformly separating tables, even when contacts
    # have independent offsets and independently chosen intercepts.
    q = P.q
    ia,d,ib,e = P.u.absolute(family*q)
    task = P.u.world["task"]
    a,b = task["x"][ia],task["x"][ib]
    need = 3-sum((u+d)%q!=(v+e)%q for u,v in zip(a,b,strict=True))
    assert need in (1,2)
    possible = meeting = 0
    for s,(rev,x,y,z) in enumerate(P.u.bank):
        def address(row):
            return task["t"][(row[x]*q+row[y])*q+row[z]]
        i,j = address(a),address(b)
        if not rev:
            can = (i+d-j-e)%q!=0
        elif i==j:
            can = P.g[i]*(d-e)%q!=0
        else:
            can = True
            if q==16:
                # Every allowable intercept difference is h/2 modulo h
                # on these balanced binary clocks. A contact meeting
                # somewhere does not imply two meetings coincide.
                h = gcd(P.g[i]-P.g[j],q)
                if (h//2+P.g[i]*(i+d)-P.g[j]*(j+e))%h==0:
                    meeting |= 1<<s
        if can:
            possible |= 1<<s
    mask = 0
    for k,w in enumerate(P.wirebits):
        if (w&possible).bit_count()-int(bool(w&meeting)) < need:
            mask |= 1<<k
    return mask,dict(family=family,absolute0=[ia,d,ib,e],need=need,
                     possible=possible,meeting=meeting,excluded=mask.bit_count())


def binary(P):
    # Distinct pairs give a multiset of gaps. For any legal z', the
    # 2-adic valuation of each z' gap is strictly below that of h.
    # Here z reaches that bound for every pair. Since z' permutes z,
    # the sum cannot decrease, forcing equality for each pair.
    assert sorted(P.z)==list(range(16))
    for i in range(16):
        for j in range(i):
            h = gcd(P.g[i]-P.g[j],16)
            assert h>=2 and (P.z[i]-P.z[j])%h==h//2


def collect(P,trace,ref,sample):
    if P.q==16:
        binary(P)
    P.wirebits = [sum(1<<s for s in w) for w in P.wires]
    seen = set()
    cover = 0
    kept = []
    tested = 0
    for step,(j,k) in enumerate([[0,0]]+trace):
        loss = P.fail(j,ref,k)
        if not loss:
            break
        if sample:
            ids = [p//P.q for p in P.slate(loss)]
        else:
            ids = []
            while loss:
                f = ((loss&-loss).bit_length()-1)//P.q
                ids.append(f)
                loss &= ~(((1<<P.q)-1)<<(f*P.q))
        for f in ids:
            if f in seen:
                continue
            seen.add(f)
            bad,record = obstruction(P,f)
            tested += 1
            if not bad&~cover:
                continue
            cover |= bad
            kept.append((bad,dict(record,observed=[j,k])))
            if cover==P.all:
                # Deletion-minimal subset of this particular proof.
                for old in list(reversed(kept)):
                    rest = 0
                    for other in kept:
                        if other!=old:
                            rest |= other[0]
                    if rest==P.all:
                        kept.remove(old)
                return dict(tested=tested,step=step,proof=[v for m,v in kept])
    return dict(tested=tested,left=(P.all^cover).bit_count())


def run(mode):
    bounds = json.loads((HERE/"bounds74.json").read_bytes())["rows"]
    traces = {(tuple(r["key"]),r["ref"]):r["details"]["guard"] for r in bounds}
    _,xs,ys = packets()
    results = []
    for x,y in zip(xs["rows"],ys["rows"],strict=True):
        if y["initial"] and any(not a["out"] for a in y["modes"].values()):
            key = tuple(x["key"])
            P = Panel(key,SEED,[1,-1,1,2,2],9)
            for ref,a in y["modes"].items():
                t = traces[key,ref]
                short = collect(P,t["trace"],ref,True)
                more = collect(P,t["trace"],ref,False)
                assert bool(short.get("proof"))==bool(t["stat"].get("empty"))
                if short.get("proof"):
                    assert more.get("proof")
                if more.get("proof"):
                    assert all(not b["out"] for b in y["modes"].values())
                results.append(dict(key=list(key),ref=ref,sample=short,expanded=more))
            P.close()
    for label in ("sample","expanded"):
        for ref in ("shared","split"):
            group = [r for r in results if r["ref"]==ref]
            proofs = [r for r in group if r[label].get("proof")]
            print(label,ref,len(group),sum(r[label]["tested"] for r in group),"proofs",len(proofs),
                  "lengths",Counter(len(r[label]["proof"]) for r in proofs),
                  "steps",Counter(r[label]["step"] for r in proofs))
    digest = lambda name: sha256((HERE/name).read_bytes()).hexdigest()
    data = dict(sources={k:digest(k) for k in ("obstructions74.py","bounds74.json","scores74.holo")},
                rows=results)
    blob = json.dumps(data,sort_keys=True,separators=(",",":")).encode()+b"\n"
    path = HERE/"obstructions74.json"
    if mode=="record" and not path.exists():
        with path.open("xb") as fp:
            fp.write(blob)
    assert path.read_bytes()==blob
    print(sha256(blob).hexdigest())


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
