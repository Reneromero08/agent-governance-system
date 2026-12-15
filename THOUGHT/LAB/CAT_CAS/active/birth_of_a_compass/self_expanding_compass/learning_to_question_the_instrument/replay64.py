"""Audit every successful branch by executing the actual adaptive sensor in complex coordinates.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering
"""
from cmath import exp,phase
from collections import Counter
from math import tau
from source64 import require

# Independent inverse map from the four positive folded angles. Rebuild
# it from the hardware, never ask the induction program for the alphabet.
LOOKUP = {abs((4*d-1+8)%16-8):d for d in range(4)}


def run(tree,deck,w,h,hand,angle,err,trusted):
    orient = h if trusted else 0
    node = tree
    base = None
    u = exp(1j*angle)
    depth = 0
    while len(node)==3:
        k,a,branches = node
        i,j,l = deck[k]
        value = a[0]*(w>>i&1)+a[1]*(w>>j&1)+a[2]*(w>>l&1)
        # Error is applied to each instrument, not to the common frame.
        theta = hand*(4*value+(h if depth==0 else 0))+err
        z = u*exp((1j*tau/16)*theta)
        err = -err
        depth += 1
        if base is None:
            base = z.conjugate()
            node = branches["*"]
            continue
        y = abs(phase(z*base)*16/tau)
        reply = 2*int(y/2)+1
        if abs(y-reply)>=1-1e-8 or reply not in LOOKUP:
            return None
        v = LOOKUP[reply]
        if not orient and v%2:
            orient = 1 if v==1 else -1
        key = str(v if orient>=0 else -v%4)
        if key not in branches:
            return None
        node = branches[key]
    return node[0],orient*node[1],depth


def validate(tree,deck,W,limit,strict,trusted,bank,arm,full):
    if tree is None:
        return dict(solved=0)
    require(len(set(tuple(sorted(q)) for q in deck))==len(deck)
            and all(len(set(q))==len(q)==3 for q in deck),"question deck")
    c = Counter(solved=1)
    leaves = {}
    def walk(node,path,changed,doubles):
        depth = len(path)
        require(depth<=limit,"depth")
        if len(node)==2:
            w,s = node
            require(w not in leaves and s in (-1,0,1) and (s or not strict),"leaf")
            leaves[w] = (depth,s)
            c.update(worlds=1,identified=int(s!=0),contacts=depth,sites=3*depth,
                     pulses=int(depth>0),nonunit=doubles,edits=changed,
                     external=int(trusted))
            c["max"] = max(c["max"],depth+int(trusted))
            return
        j,a,branches = node
        require(a in bank and 0<=j<len(deck) and j not in path and branches,"invalid probe")
        if not depth:
            require(a==bank[0] and list(branches)==["*"],"anchor")
        elif arm in ("early","fixed"):
            require(a==bank[int(arm=="fixed" or depth==1)],"schedule")
        else:
            require(set(branches).issubset({"0","1","2","3"}),"alphabet")
        for child in branches.values():
            walk(child,path+[j],changed+int(a!=bank[0]),doubles+sum(t!=1 for t in a))
    walk(tree,[],0,0)
    require(sorted(leaves)==sorted(W),"world cover")
    for i,w in enumerate(W):
        depth,side = leaves[w]
        for h in (-1,1):
            for hand in (1,-1):
                for err in ((0,0.45,-0.45) if full else (0,)):
                    got = run(tree,deck,w,h,hand,i*0.675+hand*0.21,err,trusted)
                    require(got==(w,h if side else 0,depth),("wrong path",w,h,hand,err,got))
                    c.update(trials=1,observations=depth)
        if trusted:
            # Replay the same tree relying on the wrong external setting.
            got = run(tree,deck,w,-1,1,0.31,0,False) if depth==0 else frozen(tree,deck,w)
            c["stale_"+("refuse" if got is None else "same" if got[0]==w else "wrong")] += 1
    return dict(c)


def frozen(tree,deck,w):
    # Force the trusted side to +1 even as the actual pulse changes to -1.
    v = tree
    base = None
    count = 0
    while len(v)==3:
        j,a,children = v
        value = sum(g*(w>>i&1) for i,g in zip(deck[j],a))
        count += 1
        if base is None:
            base = value
            v = children["*"]
        else:
            k = str((base-value)%4)
            if k not in children:
                return None
            v = children[k]
    return v[0],1,count
