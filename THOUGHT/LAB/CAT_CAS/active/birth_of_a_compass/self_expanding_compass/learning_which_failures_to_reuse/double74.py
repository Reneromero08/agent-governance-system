"""Post-score diagnostic. Use each deficit to constrain two new contacts jointly.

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
from itertools import combinations,permutations
import json
import sys
from panel74 import Panel,SEED,HERE
from matrix73 import deficits,bits
from audit73 import absolute,compare
from grade72 import histories
import numpy as np


def solve(key):
    P = Panel(tuple(key),SEED,[1,-1,1,2,2],9)
    U = P.u
    q = P.q
    bank = U.bank
    installed = [bank[k][0] for k in U.first]
    existing = {tuple(sorted(w[1:])) for w in bank}
    support = [t for t in combinations(range(8),3) if t not in existing]
    pool = [p for abc in support for p in permutations(abc)]
    n = len(pool)
    assert n==264
    full = (1<<n)-1
    different = [full^(63<<(6*(k//6))) for k in range(n)]
    task = U.world["task"]
    x = np.array(task["x"],dtype=np.int32)
    a,b,c = np.array(pool).T
    addr = U.t[(x[:,a]*q+x[:,b])*q+x[:,c]]
    work = Counter()

    @lru_cache(None)
    def detects(t,flag):
        # Read one failed comparison across the entire triple bank.
        # Each bit corresponds to one contact, never a pair of contacts.
        i,d,j,e = U.absolute(t)
        l,h = addr[i],addr[j]
        u,v = l+d,h+e
        if flag:
            u,v = U.z[l]+U.g[l]*u,U.z[h]+U.g[h]*v
        work["columns"] += 1
        return int.from_bytes(np.packbits((u-v)%q!=0,bitorder="little").tobytes(),"little")

    # Independent cross-check against the single-slot impossibility.
    for k in range(6):
        cols = [m for i,m in enumerate(U.orig) if i!=k]
        candidates = full
        if not deficits(cols+[U.all],U.single,U.double):
            for t in bits(deficits(cols,U.single,U.double)):
                candidates &= detects(t,installed[k])
                if not candidates:
                    break
            assert candidates==0

    rows = []
    for i,j in combinations(range(6),2):
        cols = [m for k,m in enumerate(U.orig) if k not in (i,j)]
        either = deficits(cols,U.single,U.double)
        both = deficits(cols+[U.all],U.single,U.double)
        A = B = full
        for t in bits(both):
            A &= detects(t,installed[i])
            B &= detects(t,installed[j])
            work["both"] += 1
            if not A or not B:
                break
        partners = {l:B&different[l] for l in bits(A) if B&different[l]}
        if partners:
            for t in bits(either^both):
                u = detects(t,installed[i])
                v = detects(t,installed[j])
                work["either"] += 1
                # A missing distinction forbids a whole rectangle.
                for l in list(partners):
                    if not (u>>l)&1:
                        partners[l] &= v
                        if not partners[l]:
                            del partners[l]
                if not partners:
                    break
        count = sum(m.bit_count() for m in partners.values())
        result = dict(slots=[i,j],count=count)
        if count:
            l = min(partners)
            r = next(bits(partners[l]))
            new = list(bank)
            for k,h in ((i,l),(j,r)):
                new[U.first[k]] = [installed[k],*pool[h]]
            words = list(absolute(dict(U.world,bank=new),U.id,U.first))
            assert not compare(words)
            ok,hist = histories(np.asarray([list(w) for w in words],dtype=np.int64),q)
            assert ok==1
            work["verified"] += 1
            work["histories"] += hist
            result.update(new=[new[U.first[k]] for k in (i,j)],word_digest=sha256(b"".join(words)).hexdigest())
        rows.append(result)
    detects.cache_clear()
    orig = [bank[k] for k in U.first]
    P.close()
    return dict(key=key,original=orig,results=rows,work=dict(work))


def run(mode):
    one = json.loads((HERE/"reach74.json").read_bytes())["rows"]
    assert all(not s.get("solutions") for r in one for s in r["slots"])
    rows = [solve(r["key"]) for r in one]
    solved = 0
    for r in rows:
        n = sum(s["count"] for s in r["results"])
        print(r["key"],n)
        solved += int(bool(n))
    print("solved",solved,"work",dict(sum((Counter(r["work"]) for r in rows),Counter())))
    pins = {k:sha256((HERE/k).read_bytes()).hexdigest() for k in
            ("double74.py","reach74.json","scores74.holo")}
    blob = json.dumps(dict(sources=pins,rows=rows),sort_keys=True,separators=(",",":")).encode()+b"\n"
    path = HERE/"double74.json"
    if mode=="record" and not path.exists():
        with path.open("xb") as fp:
            fp.write(blob)
    assert path.read_bytes()==blob
    print(sha256(blob).hexdigest())


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
