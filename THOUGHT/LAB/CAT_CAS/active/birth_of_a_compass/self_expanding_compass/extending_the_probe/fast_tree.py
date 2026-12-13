"""Rebuild the inherited search by pruning actions with a certificate that they cannot improve the split.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use failed price predictions to extend the reader's diagnostic language under a two-question allowance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees under an aggregate price interface
"""
from probe_revision import ROOT,check,ident
from learn_probes import plan,previous
from plan_replies import corners,dictionary,squares
from probe_memory import digest
from width_audit import OLD
import json


def parts(live,points,profile):
    groups = [0]*4
    for w,z in zip(points,profile,strict=True):
        if z:
            groups[z] |= live&(1<<(2*w))
            groups[(z%2)*2+z//2] |= live&(2<<(2*w))
    groups[0] = live^(groups[1]|groups[2]|groups[3])
    return groups


def possibly_active(live,s):
    # Every nonconstant splitter hits at least one surviving corner.
    sites = set()
    while live:
        w = ((live&-live).bit_length()-1)//2
        x,y = w%s,w//s
        for d in range(1,s):
            sites.add((d,min(x,x^d),min(y,y^d)))
        live &= live-1
    return sorted(sites)


def build(r,policy):
    mask,order = policy
    s = 1<<r
    n = s*s
    entries = [(j,row["prediction"]) for j,row in enumerate(dictionary()["entries"])
               if mask>>row["orbit"]&1]
    check(order==0 and {tuple(sorted(x)) for _,x in entries}=={(0,0,2,2),(0,3,3,3)},
          "Cannot use fast path with another grammar")
    triples = [(j,x) for j,x in entries if 3 in x]
    joint = ((d,a,b,j,prof) for d,a,b in squares(s) for j,prof in triples)
    work = 0
    def select(live,count):
        nonlocal work
        if count>=14:
            # A full triple gives worst count-6. All other actions
            # leave at least count-5. Such nodes lie on a single
            # decreasing chain since every other child has size <=6.
            # A previously skipped triple can never become full.
            for d,a,b,j,prof in joint:
                work += 1
                groups = parts(live,corners(s,d,a,b),prof)
                if groups[3].bit_count()==6:
                    return (d,a,b,j),groups
            raise ValueError("Full triple assumption failed")
        best = None
        # At most three replies occur for either profile. A split
        # balanced over three cells attains both lower bounds.
        target = [count//3+int(i<count%3) for i in range(3)]+[0]
        for d,a,b in possibly_active(live,s):
            points = corners(s,d,a,b)
            for j,prof in entries:
                work += 1
                groups = parts(live,points,prof)
                sizes = [v.bit_count() for v in groups]
                key = max(sizes),sum(v*v for v in sizes),-sizes.count(1)
                if best is None or key<best[0]:
                    best = key,(d,a,b,j),groups
                    if sorted(sizes,reverse=True)==target:
                        return best[1:]
        check(best[0][0]<count,"No splitting action")
        return best[1:]

    nodes = []
    stack = [((1<<(2*n))-1,0,None,None)]
    lengths = []
    while stack:
        live,depth,parent,port = stack.pop()
        node = dict(family=hex(live))
        if parent is not None:
            parent["next"][port] = len(nodes)
        nodes.append(node)
        if live.bit_count()==1:
            lengths.append(depth)
            continue
        act,groups = select(live,live.bit_count())
        node.update(act=act,next=[None]*4)
        for z in reversed(range(4)):
            if groups[z]:
                stack.append((groups[z],depth+1,node,z))
    check(len(lengths)==2*n,"Missing leaf")
    return dict(rank=r,nodes=nodes,maximum=max(lengths),total=sum(lengths),
                catalogue=(s-1)*(s//2)**2*len(entries),compared=work,missed=0)


def regression():
    raw = (ROOT.parent/"learning_when_to_stop"/"first.holo").read_bytes()
    check(digest(raw)==OLD,"Bad reference")
    blocks = json.loads(raw)["geometry"]["coordinates"]["data"]["blocks"]
    policy = previous()[1]
    refs = [plan(r,policy) for r in range(1,4)]+[x["tree"] for x in blocks]
    hashes = []
    for r,old in enumerate(refs,1):
        new = build(r,policy)
        check(set(old)==set(new) and all(ident(new[k])==ident(old[k]) for k in old
              if k!="compared"),f"Different greedy search at rank {r}")
        hashes.append(ident(new["nodes"]))
    check(len(hashes)==5,"Short regression")
    return hashes


if __name__=="__main__":
    print(regression())
