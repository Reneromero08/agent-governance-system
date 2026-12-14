"""Keep one integer through 32 visits and test the possible orientations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh read237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
"""

from fractions import Fraction as Q
import json

from read235 import LOG,UNIT,reverse
from read236 import axes,pair,P
from common236 import support
from rank237 import ARMS,VISITS,summary,cover,pack,unpack,advance
from bound235 import load,pins
from peel227 import save,mode,need,digest


def reports(ds,bank):
    return [tuple(tuple(round(Q(v*d["q"],2*LOG)) for v in row) for row in group)
            for d,group in zip(ds,bank,strict=True)]


def boxes(packet,readers):
    a,x,y,_ = packet
    alice = pair(*axes(a,readers[0],False),P[0])
    xs,ys = axes([l+r for l,r in zip(x,y,strict=True)],readers[1],False)
    return alice,xs,ys


def decide(base,ds,states):
    a,xs,ys = base
    if states is None:
        return [0,0]
    out = []
    for s in (1,-1):
        columns = []
        for d,(lo,hi) in zip(ds,states,strict=True):
            e = d["cap"]
            bands = [((v-e)*UNIT,(u+e)*UNIT) for u,v in zip(lo,hi,strict=True)]
            columns.append([(d["c"],*(b if s==1 else reverse(b))) for b in bands])
        u,v = (xs,ys) if s==1 else (list(map(reverse,xs)),list(map(reverse,ys)))
        out.append(support(a,u,v,columns)[-1])
    return out


def observe(entry,ds,readers):
    base = boxes(entry,readers)
    cols = reports(ds,entry[3])
    # Replace the state by a single integer after every visit.
    saved,sub,minimum = [],[],[]
    for col in cols:
        ids,best = cover(col)
        minimum.append(list(ids))
        sub.append(summary([col[i] for i in best]))
        need(summary([col[i] for i in ids])==summary(col),"Cover")
    code = None
    for j,rows in enumerate(zip(*cols,strict=True),1):
        if j==1:
            code = pack(ds,[summary([v]) for v in rows])
        else:
            code = advance(ds,code,rows)
        need(code.bit_length()<=499,"Overflow")
        if j in (1,8,VISITS):
            saved.append(decide(base,ds,unpack(ds,code)))
    full = tuple(map(summary,cols))
    need(unpack(ds,code)==full,"Lost rank window")
    need(decide(base,ds,full)==saved[-1],"Decision")
    selected = decide(base,ds,tuple(sub))
    return dict(code=code,traces=saved,alternative=selected,cover=minimum,
                different=[int(a!=b) for a,b in zip(sub,full,strict=True)])


def run(write):
    src = pins("stream237.json","register237.json","read237.py","rank237.py")
    data = load("stream237.json")
    need(src["register237.json"]==data["seed"],"Seed")
    opts = [load("bound236.json")["options"][h] for h in ARMS]
    readers = load("bound235.json")["readers"]
    decisions = {}
    for k,v in data["samples"].items():
        decisions[k] = [observe(entry,opts,readers) for entry in v]
        print(k,len(v),flush=True)
    raw = (json.dumps(dict(inputs=src,calls=decisions),sort_keys=True,separators=(",",":"))+"\n").encode()
    save("read237.json",raw,write)
    print(digest(raw))


if __name__=="__main__":
    run(mode())
