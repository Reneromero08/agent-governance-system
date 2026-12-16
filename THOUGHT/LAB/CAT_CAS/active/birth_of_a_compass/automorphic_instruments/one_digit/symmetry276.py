"""Learn what the passive rows erase and find a minimal-support intervention.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights
"""
from fractions import Fraction
import json
import sys


def guard(event,args):
    if event in ("open","exec","compile","import","builtins.input") or event.startswith(
            ("os.","socket.","ctypes.","subprocess.")):
        raise PermissionError(event)


def kernel(rows):
    n = len(rows[0])
    pivots = {}
    for row in rows:
        x = {i:Fraction(v) for i,v in enumerate(row) if v}
        while x:
            j = min(x)
            if j not in pivots:
                pivots[j] = {k:v/x[j] for k,v in x.items()}
                break
            a = x[j]
            for k,v in pivots[j].items():
                q = x.get(k,0)-a*v
                if q:
                    x[k] = q
                else:
                    x.pop(k,None)
    basis = []
    for f in sorted(set(range(n))-set(pivots)):
        x = [0]*n
        x[f] = 1
        for k in sorted(pivots,reverse=True):
            x[k] = -sum(v*x[j] for j,v in pivots[k].items() if j!=k)
        if not all(v==int(v) for v in x):
            raise ArithmeticError("noninteger response basis")
        basis.append(list(map(int,x)))
    return basis


def learn(table):
    raw,actions = table["passive"],table["active"]
    n = len(raw[0])
    before = kernel(raw)
    after = kernel(raw+actions)
    if len(before)==len(after):
        return dict(rank=n-len(before),lift=0,actions=[])
    def moves(row):
        return any(sum(x*y for x,y in zip(row,b,strict=True)) for b in before)
    groups = {}
    for cmd,a in enumerate(actions):
        if moves(a):
            groups.setdefault(tuple(a),[]).append(cmd)
    # Prefer a row that depends on as few independent knobs as possible.
    # Break ties by repeatability across distinct commands.
    v = min(groups,key=lambda x:(sum(map(bool,x)),-len(groups[x]),x))
    if len(kernel(raw+[v]))!=len(after):
        raise ValueError("one independent intervention does not span this rig")
    control = [a for a in actions if tuple(a)!=v]
    classes = {}
    for j,sig in enumerate(zip(*before)):
        classes.setdefault(sig,[]).append(j)
    return dict(rank=n-len(before),lift=len(before)-len(after),
                remaining=after,before=before,classes=list(classes.values()),
                support=[j for j,x in enumerate(v) if x],row=v,
                equivalent=len(groups[v]),actions=groups[v],
                lifting=sum(map(len,groups.values())),other_rank=n-len(kernel(raw+control)))


if __name__=="__main__":
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        raise SystemExit("use -I -B")
    table = json.load(sys.stdin)
    sys.addaudithook(guard)
    print(json.dumps(learn(table),indent=2))
