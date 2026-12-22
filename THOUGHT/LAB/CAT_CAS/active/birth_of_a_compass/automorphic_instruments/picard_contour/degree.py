"""Check the continuous enclosure witness with integers and two degree algorithms.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error contour.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: argument principle on the certified angular pair
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
from hashlib import sha256
import json
from pathlib import Path
import sys


def need(test, msg):
    if not test:
        raise ValueError(msg)


def cycle(seq):
    return zip(seq,seq[1:]+seq[:1])


def check_path(arcs):
    # In z=s-1 coordinates. Strict advancement and one perimeter of
    # travel prevent skipping a corner, winding twice or backtracking.
    w,h = 3*4096,12*4096
    need(arcs and arcs[0][0][:2]==[-w,0],"base")
    travel = 0
    for (a,c),(b,_) in cycle(arcs):
        x,y = a[:2]
        u,v = b[:2]
        need(-w<=x<=w and 0<=y<=h and type(c) is int and c>0,"domain")
        need((y==v==0 and x<u) or (x==u==w and y<v)
             or (y==v==h and x>u) or (x==u==-w and y>v),"gap")
        travel += abs(x-u)+abs(y-v)
        need(len(a)==4 and all(len(box)==2 for box in a[2:]),"shape")
        need(all(type(l) is type(r) is int and l<=r
                 for box in a[2:] for l,r in box),"intervals")
    need(travel==4*w+2*h,"perimeter")


def lift(word):
    steps = [(b-a)%4 for a,b in cycle(word)]
    need(2 not in steps,"disjoint half-planes")
    net = sum(-1 if t==3 else t for t in steps)
    need(net%4==0,"closure")
    return net//4


def ray(points,u,v):
    # Rotate and scale to put the test ray along the positive x-axis.
    seq = [(u*x+v*y,u*y-v*x) for x,y in points]
    n = 0
    for (x,y),(a,b) in cycle(seq):
        cross = x*b-a*y
        n += int(y<=0<b and cross>0)-int(b<=0<y and cross<0)
    return n


def degree(arcs,k):
    word,clear = [],[]
    for (p,c),(q,_) in cycle(arcs):
        (l,r),(b,t) = p[k]
        (L,R),(B,T) = q[k]
        margins = [min(l,L),min(b,B),-max(r,R),-max(t,T)]
        slack = max(margins)-c
        need(slack>0,"clearance")
        clear.append(slack)
        word.append(margins.index(max(margins)))
    n = lift(word)
    need(lift(word[::-1])==-n,"reverse walk")
    for side in (0,1):
        pts = [(a[k][0][side],a[k][1][side]) for a,_ in arcs]
        for u,v in ((1,0),(0,1),(3,4),(-5,-12)):
            need(ray(pts,u,v)==n and ray(pts[::-1],u,v)==-n,"ray")
    return dict(winding=n,lower_ticks=min(clear),word="".join("ENWS"[t] for t in word))


def reject(fn,reason):
    try:
        fn()
    except ValueError as e:
        need(str(e)==reason,"unexpected rejection")
        return
    raise ValueError("negative control accepted")


def run():
    data = json.loads(Path("contour.json").read_bytes())
    need(data["scale"]==10**6 and data["divisor"]==4096,"scales")
    arcs = data["arcs"]
    check_path(arcs)
    out = {name:degree(arcs,k) for k,name in enumerate(("plus","minus"),2)}
    damaged = [[arcs[0][0],10**50]]+arcs[1:]
    for k in (2,3):
        reject(lambda:degree(damaged,k),"clearance")
    corner = [3*4096,0]
    reject(lambda:check_path([e for e in arcs if e[0][:2]!=corner]),"gap")
    # A diameter has two nonzero endpoints and a zero on its interior.
    toy = [([0,0,[[x,x],[0,0]]],1) for x in (-10,10)]
    reject(lambda:degree(toy,2),"clearance")
    # Read line data only after fixing both degrees and running controls.
    raw = Path("../picard_pair/segment.json").read_bytes()
    need(sha256(raw).hexdigest()=="8eec1d6b542813dfde48a32ef4a661576b7f1ced1d24c34ec76f839e47707945","line drift")
    seg = json.loads(raw)
    need(seg["complete"] and not seg["unresolved"] and seg["cells"]==12*seg["divisor"],"coverage")
    for name,row in out.items():
        roots = seg["roots"][name]
        need(all(r["simple"] and 0<r["lo"]<=r["hi"]<seg["cells"] for r in roots),"line")
        need(all(a["hi"]<b["lo"] for a,b in zip(roots,roots[1:])),"overlap")
        row["line"] = len(roots)
        row["surplus"] = row["winding"]-len(roots)
    return dict(edges=len(arcs),scale=data["scale"],counts=out)


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    report = run()
    if sys.argv[1:]:
        need(report==json.loads(Path("degree.json").read_bytes()),"result drift")
        print("Degree, line comparison and controls replayed")
    else:
        print(json.dumps(report,indent=2))
