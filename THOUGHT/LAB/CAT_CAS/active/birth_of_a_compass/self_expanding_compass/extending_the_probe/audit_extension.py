"""Verify the complete signed partition using the eight-input truth tables and independently traverse its costs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use failed price predictions to extend the reader's diagnostic language under a two-question allowance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees under an aggregate price interface
"""
from functools import lru_cache
from itertools import combinations

import numpy as np

from fast_tree import build,check,dictionary,ident,previous
from price_oracle import Meter
from pilot_effects import audit
from width_audit import edges


@lru_cache(None)
def profile(j):
    entry = dictionary()["entries"][j]
    tables = entry["tables"]
    def win(label):
        targets = [(v%4)^(label if v>=4 else 0) for v in range(8)]
        conflicts = [(a,b) for a,b in combinations(range(8),2) if targets[a]!=targets[b]]
        pending = [{(a,b) for a,b in conflicts if (t>>a^t>>b)&1==0} for t in tables]
        head = min(range(3),key=lambda k:len(pending[k]))
        fixed = any(not a.intersection(b) for a,b in combinations(pending,2))
        def branch(z):
            waiting = {(a,b) for a,b in pending[head] if tables[head]>>a&1==z}
            return any(not waiting.intersection(missed) for missed in pending)
        return int(fixed)+2*int(branch(0) and branch(1))
    result = tuple(win(k) for k in range(4))
    check(result==entry["prediction"],"Wrong table semantics")
    return result


def partitions(tree):
    s = 1<<tree["rank"]
    n = s*s
    nodes = tree["nodes"]
    mask = previous()[1][0]
    stack = [(0,(1<<(2*n))-1,0)]
    seen = set()
    charge = depth = leaves = 0
    while stack:
        i,alive,k = stack.pop()
        check(i not in seen and alive==int(nodes[i]["family"],16),"Live set mismatch")
        seen.add(i)
        if "act" not in nodes[i]:
            check(alive.bit_count()==1 and not leaves&alive,"Ambiguous leaf")
            leaves |= alive
            depth = max(depth,k)
            continue
        charge += alive.bit_count()
        d,a,b,j = nodes[i]["act"]
        check(0<d<s and 0<=a<a^d<s and 0<=b<b^d<s and
              mask>>dictionary()["entries"][j]["orbit"]&1,"Illegal menu")
        groups = [alive,0,0,0]
        for label,z in enumerate(profile(j)):
            x,y = a^(d*(label%2)),b^(d*(label//2))
            for wiring in (0,1):
                state = (1<<(2*(x+s*y)+wiring))&alive
                answer = z if not wiring else (0,2,1,3)[z]
                if answer:
                    groups[0] &= ~state
                    groups[answer] |= state
        for child,group in zip(nodes[i]["next"],groups,strict=True):
            check(bool(group)==(child is not None),"Lost branch")
            if group:
                stack.append((child,group,k+1))
    check(leaves==(1<<(2*n))-1 and len(seen)==len(nodes) and charge==tree["total"]
          and depth==tree["maximum"],"Incomplete coverage")


def boolean(r,q):
    n = 4**r
    x = np.arange(n)
    out = np.zeros(n,np.uint8)
    for t in q:
        if len(t)==3:
            check(t[0]==0 and t[1]==t[2],"Unsupported calibration")
            value = x>>t[1]&1
        else:
            check(len(t) in (2,4) and 0<=t[0]<t[1]<2*r,"Invalid term")
            value = (x>>t[0])&(x>>t[1])&1
            if len(t)==4:
                check(t[2] not in t[:2] and 0<=t[2]<2*r and t[3] in (0,1),"Invalid gate")
                value &= (x>>t[2])^t[3]
        out ^= value.astype(np.uint8)
    return int.from_bytes(np.packbits(out,bitorder="little"),"little")


class TreeMeter(Meter):
    # Same bottom-up traversal for every translated population as
    # the earlier meter. Avoid storing O(n^2) Python edge triples.
    def __init__(self,r):
        tree = build(r,previous()[1])
        partitions(tree)
        self.tree = tree
        self.r = r
        self.n = n = 4**r
        base,terms = audit(tree)
        check(terms==sorted(edges(r)),"Unsupported decomposition")
        self.edge_hash = ident([p[:2] for p in terms])
        # Equality of translated weighted matchings is necessary and
        # sufficient for identical bills on every binary task.
        bag = {tuple(p) for p in terms}
        fixed = [d for d in range(n) if all((min(i^d,j^d),max(i^d,j^d),c) in bag
                 for i,j,c in terms)]
        check(fixed==[0,1<<(r-1)] and len(terms)+1<n//len(fixed),"Missing width bound")
        self.class_for = [sorted(w^d for d in fixed) for w in range(n)]
        self.bound = dict(pairs=len(terms),single_bill_max=len(terms)+1,classes=n//len(fixed),
                          invisible=fixed,both_cross=2*r-2,one_cross=r+r//2,required=2*r-1)
        check(max(2*r-2,r+r//2)<2*r-1,"Quadratic obstruction not established")
        self.nodes = []
        for node in tree["nodes"]:
            bits = int(node["family"],16)
            self.nodes.append((bits.bit_count(),bits.bit_length()-1,
                               [i for i in node.get("next",[]) if i is not None]))
        self.memo = {}
        self.full = (1<<n)-1
        x = np.arange(n,dtype=np.uint16)
        self.index = x[:,None]^x[None,:]
        self.reference = self.read(0)[0]
        check(base==self.reference,"Wrong structural cost")
        self.lookups = {}

    def price(self,q):
        key = tuple(map(tuple,q))
        if key not in self.lookups:
            self.lookups[key] = self.read(boolean(self.r,q))
        return self.lookups[key]
