"""A paired failure can manufacture two matches in the anonymous test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh witness285.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 attribute a second component with unresolved wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: binary decision on signed synthetic coefficient paths
"""
from pathlib import Path
import json

from bound285 import archive, S, Q, check, pin, save
from verify283 import TICK, ERROR, contrasts, read_slot
from verify285 import graph, matching


def point(row):
    x,_,b,c,u,_,_ = [Q(l+h,2*S) for l,h in row]
    y = x*x-1
    z = (x,y,b,c,u,x*u,y*b)
    check(all(l<=v*S<=h for (l,h),v in zip(row,z,strict=True)),"box")
    return z


def trace(x,g,tags,prog):
    # At amplitude x take affine drift -(x-g)*(5-2t)/3.
    # Amplitude g has zero drift. The rival fault positions differ.
    word = []
    for t,sign in enumerate(tags):
        base = TICK*sign*g
        other = TICK*(x*sign-(x-g)*Q(5-2*t,3))
        y = other if t==1 else base if t==5 else (base+other)/2
        check(t==1 or abs(y-base)<=ERROR,"candidate noise")
        check(t==5 or abs(y-other)<=ERROR,"actual noise")
        word.append(y)
    l,r = read_slot(word,prog)
    check(all(l<=v*TICK*prog[0]<=r for v in (x,g)),"fit")
    return l,r


def run():
    bank,_ = archive()
    a,b = map(point,(bank[57],bank[38]))
    plan = json.loads(Path("access283.json").read_bytes())["design"]["answer"]
    tags = plan["tags"]
    programs = [contrasts(s,z) for s,z in zip(tags,plan["contrasts"],strict=True)]
    m = [(99*u+v)/100 for u,v in zip(a,b,strict=True)]
    t = list(a)
    edges = [(1,1),(2,2),(5,4),(6,6)]
    targets = [m[:],t[:]]
    diffs = []
    for i,j in edges:
        diffs.append(str(m[i]-t[j]))
        targets[0][i] = targets[1][j] = (m[i]+t[j])/2
    before = m[:],t[:]
    def measure():
        left,right = [[trace(v,g,tags[k],programs[k]) for v,g in zip(row,targets[k],strict=True)]
                      for k,row in enumerate([m,t])]
        return graph(left,right)
    honest = measure()
    try:
        # Both sides of address 0 can break. Each copies the opposite
        # path's third-index amplitude. Counting disjoint pairs now gives six.
        m[0] = targets[0][0] = t[3]
        t[0] = targets[1][0] = m[3]
        spoiled = measure()
    finally:
        m[0],t[0] = before[0][0],before[1][0]
        check(before==(m,t),"restore")
    check(matching(honest)<6<=matching(spoiled),"counterexample")
    check(sum((mask>>i)&1 for i,mask in enumerate(spoiled))<6,"labelled control")
    return dict(inputs={k:pin(k) for k in ("witness285.py","verify285.py","audit285.json")},
                pair=[57,38],share="1/100",edges=edges,differences=diffs,
                graphs=[honest,spoiled],matches=[matching(honest),matching(spoiled)])


if __name__=="__main__":
    d = run()
    print(d["graphs"],d["matches"])
    save("witness285.json",d)
