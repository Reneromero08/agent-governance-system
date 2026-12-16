"""Post-score inverse design. A counterexample rules out complete classes of edits.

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
from itertools import combinations,permutations
from functools import lru_cache
from hashlib import sha256
import json
import sys
import numpy as np
import z3

from panel74 import HERE,Panel,SEED
from matrix73 import deficits,mask
from audit73 import compare,absolute
from grade72 import histories


def solve(key):
    P = Panel(tuple(key),SEED,[1,-1,1,2,2],9)
    U = P.u
    q = U.q
    task = U.world["task"]
    current = [U.bank[i] for i in U.first]
    used = {tuple(sorted(w[1:])) for w in U.bank}
    supports = [s for s in combinations(range(8),3) if s not in used]
    pool = current+[[flag,*abc] for s in supports for flag in (0,1) for abc in permutations(s)]
    flags,i,j,k = np.array(pool,dtype=np.int32).T
    x = np.array(task["x"],dtype=np.int32)
    addr = U.t[(x[:,i]*q+x[:,j])*q+x[:,k]]
    ctx = z3.Context()
    variables = [z3.Bool("a%d"%i,ctx=ctx) for i in range(len(pool))]
    s = z3.SolverFor("QF_FD",ctx=ctx)
    for begin in range(6,len(pool),12):
        s.add(z3.AtMost(*variables[begin:begin+12],1))
    for flag in (0,1):
        s.add(z3.PbEq([(v,1) for v,g in zip(variables,flags,strict=True) if g==flag],
                     sum(w[0]==flag for w in current),ctx=ctx))

    @lru_cache(None)
    def column(col):
        # For the six proposed contacts only, across every witness.
        t = addr[::q,col]
        r = (t[:,None,None]+U.h[None,None,:])%q
        if flags[col]:
            address = (t[:,None,None]+U.h[None,:,None])%q
            val = (U.z[address]+U.g[address]*r)%q
        else:
            val = np.broadcast_to(r,(len(t),q,q))
        return mask(val[U.left,:,None,:]!=val[U.right,None,:,:])

    assert [column(k) for k in range(6)]==U.orig
    rules = set()
    rounds = []
    denied = []
    cap = 0
    while cap<=6:
        # Slot assignments within a contact type are interchangeable.
        bound = z3.PbGe([(v,1) for v in variables[:6]],6-cap)
        status = s.check(bound)
        if status==z3.unsat:
            denied.append([cap,len(rules)])
            cap += 1
            continue
        assert status==z3.sat
        model = s.model()
        pick = [i for i,v in enumerate(variables) if z3.is_true(model.eval(v))]
        assert len(pick)==6 and sum(i>=6 for i in pick)==cap
        fail = deficits((column(i) for i in pick),U.single,U.double)
        log = dict(cap=cap,pick=pick,bad=fail.bit_count(),new=[])
        rounds.append(log)
        if not fail:
            bank = list(U.bank)
            for flag in (0,1):
                replace = [k for k in range(6) if k not in pick and flags[k]==flag]
                supply = [i for i in pick if i>=6 and flags[i]==flag]
                for slot,new in zip(replace,supply,strict=True):
                    bank[U.first[slot]] = pool[new]
            words = list(absolute(dict(U.world,bank=bank),U.id,U.first))
            assert not compare(words)
            ok,total = histories(np.array([list(w) for w in words],dtype=np.int64),q)
            assert ok==1
            break
        # For each sampled world family, add distinct violated inequalities.
        # The observed failure supplies the constraint, never a proposed repair.
        for f in [pos//q for pos in P.slate(fail)]:
            a,d,b,e = U.absolute(f*q)
            l,h = addr[a],addr[b]
            need = 3-int(np.count_nonzero((x[a]+d-x[b]-e)%q))
            for r in range(q):
                y = np.where(flags,U.z[l]+U.g[l]*(l+d+r),l+d+r)
                z = np.where(flags,U.z[h]+U.g[h]*(h+e+r),h+e+r)
                hits = (y-z)%q!=0
                if not hits[pick].sum()<need:
                    continue
                # Add only inequalities violated by this proposal.
                label = (need,np.packbits(hits).tobytes())
                if label in rules:
                    continue
                rules.add(label)
                indices = np.flatnonzero(hits)
                if len(indices)<need:
                    s.add(z3.BoolVal(False,ctx=ctx))
                else:
                    s.add(z3.PbGe([(variables[k],1) for k in indices],need))
                log["new"].append(f*q+r)
        assert log["new"]
    column.cache_clear()
    P.close()
    return dict(key=key,original=current,lower=denied,rounds=rounds,distinct=len(rules),
                best=cap if cap<=6 else None,bank=[bank[i] for i in U.first] if cap<=6 else None,
                events=total if cap<=6 else 0)


def run(mode):
    old = json.loads((HERE/"double74.json").read_bytes())["rows"]
    rows = []
    for item in old:
        r = solve(item["key"])
        assert (r["best"]==2)==any(slot["count"] for slot in item["results"])
        assert r["best"] is None or r["best"]>=2
        print(r["key"],r["best"],len(r["rounds"]),r["distinct"],flush=True)
        rows.append(r)
    pins = {k:sha256((HERE/k).read_bytes()).hexdigest() for k in
            ("min74.py","double74.json","scores74.holo")}
    data = dict(sources=pins,z3=z3.get_version_string(),rows=rows)
    blob = json.dumps(data,sort_keys=True,separators=(",",":")).encode()+b"\n"
    path = HERE/"min74.json"
    if mode=="record" and not path.exists():
        with path.open("xb") as fp:
            fp.write(blob)
    assert path.read_bytes()==blob
    print(sum(r["events"] for r in rows),sha256(blob).hexdigest())


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
