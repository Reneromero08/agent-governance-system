"""Exact one-slot diagnostic after the failed probe. Solve the missing inequalities.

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
from itertools import permutations
import json
import sys

from generate74 import HERE,Panel,SEED,grade
from matrix73 import deficits,bits


def solve(P,slot):
    U = P.u
    q = P.q
    fixed = [col for j,col in enumerate(U.orig) if j!=slot]
    deficit = deficits(fixed,U.single,U.double)
    assert U.failed & ~deficit == 0
    # Grant a hypothetical new contact that separates every comparison.
    impossible = deficits(fixed+[U.all],U.single,U.double)
    if impossible:
        return dict(why="quota",pair=U.absolute(next(bits(impossible))))
    rows = U.world["task"]["x"]
    lookup = U.world["task"]["t"]
    forced = {}
    needs = []
    for pos in bits(deficit):
        a,d,b,e = U.absolute(pos)
        if d==e:
            change = [j for j in range(8) if rows[a][j]!=rows[b][j]]
            if len(change)==1:
                forced[change[0]] = [a,d,b,e]
                if len(forced)>3:
                    return dict(why="sites",evidence=list(forced.values()))
        needs.append((rows[a],d,rows[b],e))
    seen = {tuple(sorted(w[1:])) for w in U.bank}
    flag = U.bank[U.first[slot]][0]
    tried = comparisons = 0
    solutions = []
    for i,j,k in permutations(range(8),3):
        if not set(forced).issubset((i,j,k)) or tuple(sorted((i,j,k))) in seen:
            continue
        tried += 1
        for A,d,B,e in needs:
            comparisons += 1
            x = lookup[(A[i]*q+A[j])*q+A[k]]
            y = lookup[(B[i]*q+B[j])*q+B[k]]
            u = P.z[x]+P.g[x]*(x+d) if flag else x+d
            v = P.z[y]+P.g[y]*(y+e) if flag else y+e
            if (u-v)%q==0:
                break
        else:
            solutions.append([flag,i,j,k])
    if solutions:
        first = grade(P,slot,solutions[0])
        assert not first["bad"]
    return dict(why="solved" if solutions else "coverage",tried=tried,comparisons=comparisons,
                sites=sorted(forced),needs=len(needs),solutions=solutions,
                events=first["events"] if solutions else 0)


def run(mode):
    receipt = json.loads((HERE/"edits74.json").read_bytes())
    rows = []
    totals = Counter()
    for item in receipt["rows"]:
        key = item["key"]
        P = Panel(tuple(key),SEED,[1,-1,1,2,2],9)
        assert len(P.u.bank)==12
        slots = [solve(P,k) for k in range(6)]
        n = sum(len(s.get("solutions",[])) for s in slots)
        totals["solvable_panels"] += int(n>0)
        totals["solutions"] += n
        for s in slots:
            totals[s["why"]] += 1
            for k in ("tried","comparisons","events"):
                totals[k] += s.get(k,0)
        rows.append(dict(key=key,slots=slots))
        print(key,n,[r["why"] for r in slots])
        P.close()
    pins = {k:sha256((HERE/k).read_bytes()).hexdigest() for k in
            ("edits74.json","reach74.py","generate74.py")}
    blob = json.dumps(dict(sources=pins,rows=rows),sort_keys=True,separators=(",",":")).encode()+b"\n"
    path = HERE/"reach74.json"
    if mode=="record" and not path.exists():
        with path.open("xb") as fp:
            fp.write(blob)
    assert path.read_bytes()==blob
    print(dict(totals),sha256(blob).hexdigest())


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
