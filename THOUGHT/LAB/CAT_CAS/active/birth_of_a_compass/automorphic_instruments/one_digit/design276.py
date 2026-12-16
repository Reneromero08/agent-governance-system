"""Compile the discovered calibration and a fixed code for this reference archive.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights
"""
from itertools import combinations
import json
import sys
import numpy as np

R = 2.01e-6
GAP = 0.0480001
FAULTS = 1


def guard(event,args):
    if event in ("open","exec","compile","import","builtins.input") or event.startswith(
            ("os.","socket.","ctypes.","subprocess.")):
        raise PermissionError(event)


def ranges(pair,w):
    kind,i,j = pair
    x,y = w[i],w[j]
    if kind=="mix":
        a,b = np.abs(x+y),np.abs(x-y)
        if min(a.min(),b.min())<=2*R:
            return None
        lo = np.minimum((a-2*R)/b,a/(b+2*R))
        hi = np.maximum((a+2*R)/b,a/(b-2*R))
    else:
        a,b = np.abs(x),np.abs(y)
        if min(a.min(),b.min())<=R:
            return None
        lo,hi = (a-R)/(b+R),(a+R)/(b-R)
    return lo,hi


def rows(w,ids,arm):
    for i,j in combinations(ids,2):
        for k in (("raw","mix") if arm[i]==arm[j] else ("cross",)):
            key = k,i,j
            out = ranges(key,w)
            if out is not None:
                yield key,out


def choose(codes,n):
    mask = (1<<n)-1
    def step(state,w):
        return [(s&~w)|((state[t-1]&w) if t else 0) for t,s in enumerate(state)]
    def fresh():
        return [mask]+[0]*(2*FAULTS)
    state = fresh()
    used,picked,path = set(),[],[]
    while any(state):
        left = 0
        for z in state:
            left |= z
        best,value = None,(0,)
        for p,w in codes.items():
            if not used.intersection(p[1:]):
                score = ((left&w).bit_count(),)+tuple((z&w).bit_count() for z in state[:-1])
                if score>value and score[0]:
                    best,value = p,score
        if best is None:
            break
        state = step(state,codes[best])
        picked.append(best)
        used.update(best[1:])
        path.append([best,[z.bit_count() for z in state]])
    if not any(state):
        for x in picked[::-1]:
            test = fresh()
            for p in picked:
                if p!=x:
                    test = step(test,codes[p])
            if not any(test):
                picked.remove(x)
    return picked,path


def shifts(picked,w,n):
    # A passive common explanation must cover one and the same real
    # difference in log gain. Check endpoints, including the control band.
    fixed = np.zeros((w.shape[1]-n,n),np.int16)
    windows = []
    for p in picked:
        lo,hi = np.log(ranges(p,w))
        left = lo[n:,None]-hi[None,:n]-GAP
        right = hi[n:,None]-lo[None,:n]+GAP
        if p[0]=="cross":
            windows.append((left,right))
        else:
            fixed += (left>0)|(right<0)
    def depth(point):
        d = fixed.copy()
        for a,b in windows:
            d += (point<a)|(point>b)
        return d
    free = depth(0)
    inside = depth(-GAP)
    for a,b in windows:
        free = np.minimum(free,depth(a))
        inside = np.minimum(inside,depth(a.clip(-GAP,GAP)))
    return free,inside


def design(payload):
    data,cal = payload["data"],payload["controls"]
    r = np.asarray(data["single"],float)/float(data["scale"])
    ids = payload["ids"]
    arm = {j:k//(len(ids)//2) for k,j in enumerate(ids)}
    a,b = np.asarray(list(combinations(range(len(r)),2))).T
    w = np.vstack((r,r[a]+r[b])).T.copy()
    n = len(r)
    codes = {}
    for p,(lo,hi) in rows(w,ids,arm):
        # Conservative design: each cross vote must tolerate all residual
        # gain shifts compatible with one common good calibration.
        upper = hi*np.exp(GAP*(1+(p[0]=="cross")))
        bits = (lo[n:,None]>upper[None,:n])|(lo[None,:n]>upper[n:,None])
        codes[p] = int.from_bytes(np.packbits(bits,bitorder="little").tobytes(),"little")
    picked,path = choose(codes,len(a)*n)
    free,inside = shifts(picked,w,n)
    used = {i for _,x,y in picked for i in (x,y)}
    # Compile the shortest responses that isolate nuisance, taking the
    # largest minimum signal first. Count controls by measured deficits.
    available = sorted((float(np.min(abs(w[i]))),cmd,i) for cmd,i in cal if i not in used)
    pilots = []
    stages = []
    while True:
        d = np.minimum(inside,free+len(pilots))
        hits = (d.min(axis=1)>2*FAULTS)
        stages.append(dict(controls=len(pilots),guaranteed=int(hits.sum()),
                           unresolved=int(np.count_nonzero(d<=2*FAULTS)),minimum=int(d.min())))
        if hits.all() or d.min()==inside.min() or not available:
            break
        safety,cmd,i = available.pop()
        if safety<=R:
            break
        if i not in used:
            used.add(i)
            pilots.append([cmd,i])
    return dict(candidates=len(codes),comparisons=len(a)*n,path=path,
                bank=picked,pilots=pilots,stages=stages)


if __name__=="__main__":
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        raise SystemExit("use -I -B")
    payload = json.load(sys.stdin)
    sys.addaudithook(guard)
    print(json.dumps(design(payload),indent=2))
