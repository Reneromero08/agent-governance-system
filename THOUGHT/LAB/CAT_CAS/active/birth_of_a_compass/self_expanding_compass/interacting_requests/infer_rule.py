"""Find all shortest expressions for partner differences from the small recovered interactions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B pilot_effects.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer missing interactions by perturbing tasks and observing the inherited controller's response costs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible software query trees with public hypothetical tasks
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PILOT = "e86db13fc9f184cb7d7355859cb449975421ece84f42850786325ed868584745"
UNARY = ("neg","inv","left","right")
BINARY = ("and","or","xor","add","sub")
NAMES = ("0","1","x","y","w")


def check(ok,why):
    if not ok:
        raise ValueError(why)


def witnesses():
    raw = (ROOT/"pilot.json").read_bytes()
    check(sha256(raw).hexdigest()==PILOT,"Unsealed interaction data")
    rows = []
    costs = set()
    for r,record in enumerate(json.loads(raw)["studies"],1):
        n = 4**r
        check(r<=3 and record["worlds"]==n,"Unexpected pilot rank")
        partners = [0]*n
        for i,j,weight in record["model"]["edges"]:
            check(0<=i<j<n and not partners[i] and not partners[j],"Invalid matching")
            partners[i] = partners[j] = i^j
            costs.add(weight)
        for j,t in enumerate(partners):
            y,x = divmod(j,1<<r)
            rows.append((r,(0,1,x,y,j),t))
    check(len(rows)==84 and len(costs)==1,"Incomplete pilot or variable charge")
    return rows,costs.pop()


def scalar(expr,r,w):
    y,x = divmod(w,1<<r)
    values = (0,1,x,y,w)
    mask = 4**r-1
    def visit(node):
        if isinstance(node,str):
            return values[NAMES.index(node)]
        op = node[0]
        a = visit(node[1])
        if len(node)==2:
            return {"neg":-a,"inv":~a,"left":2*a,"right":a//2}[op]&mask
        b = visit(node[2])
        return {"and":a&b,"or":a|b,"xor":a^b,"add":a+b,"sub":a-b}[op]&mask
    return visit(expr)


def search():
    rows,price = witnesses()
    # Pack the training rows into the bits of one integer. Each
    # 2r-bit lane has one empty guard for shifts, carries and borrow.
    inputs = [0]*len(NAMES)
    offset = mask = guard = goal = 0
    for r,values,target in rows:
        for i,value in enumerate(values):
            inputs[i] |= value<<offset
        mask |= (4**r-1)<<offset
        guard |= (4**r)<<offset
        goal |= target<<offset
        offset += 2*r+1
    levels = [list(zip(inputs,NAMES,strict=True))]
    def extend(size):
        if not size:
            yield from levels[0]
            return
        for a,expr in levels[size-1]:
            for op,y in zip(UNARY,(guard-a,mask^a,a<<1,a>>1),strict=True):
                yield y&mask,[op,expr]
        for k in range(size):
            for a,expr in levels[k]:
                for b,other in levels[size-1-k]:
                    for op,y in zip(BINARY,(a&b,a|b,a^b,a+b,(a|guard)-b),strict=True):
                        yield y&mask,[op,expr,other]
    work = []
    for size in range(4):
        trials = 0
        exact = []
        layer = []
        for ys,program in extend(size):
            trials += 1
            if ys==goal:
                exact.append(program)
            if 0<size<3:
                layer.append((ys,program))
        work.append(trials)
        if exact:
            check(all(scalar(p,r,v[-1])==t for p in exact for r,v,t in rows),"Packing error")
            return dict(pilot=PILOT,exact=exact,checked=work,weight=price)
        if size:
            levels.append(layer)
    raise ValueError("No exact program through three operators")


def save(name,data,write):
    raw = json.dumps(data,sort_keys=True,separators=(",",":")).encode("ascii")+b"\n"
    path = ROOT/name
    if write:
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Replay failed")
    print(name,len(raw),sha256(raw).hexdigest())


if __name__=="__main__":
    check(sys.argv[1:] in (["check"],["record"]),"Use check or record")
    candidate = search()
    print(candidate["checked"],len(candidate["exact"]),candidate["exact"][:4])
    save("rule.json",candidate,sys.argv[1]=="record")
