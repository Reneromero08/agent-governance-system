"""Independently traverse the inherited tree, evaluating all hidden origins in parallel with bit sets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter
"""
from collections import Counter
import numpy as np

from build_questions import check


def boolean(r,program):
    table = 0
    for w in range(4**r):
        bit = 0
        for op,i,j in program:
            left = (w//(2**i))%2
            right = (w//(2**j))%2
            bit ^= [left,int(left!=right),left*right,max(left,right)][op]
        table |= bit<<w
    return table


def terminals(tree):
    n = 4**tree["rank"]
    weight = Counter()
    paired = ((1<<(2*n))-1)//3
    for node in tree["nodes"]:
        if "act" not in node:
            continue
        f = int(node["family"],16)
        if f&(f>>1)&paired:
            continue
        a = (f&-f).bit_length()-1
        b = f.bit_length()-1
        check(f.bit_count()==2 and a%2==b%2,"Unsupported class proof")
        weight[(a//2,b//2)] += 2
    # A weighted graph is uniquely specified by all cut prices.
    # A singleton price difference gives weighted degree. The two
    # degrees less the pair difference gives twice their edge weight.
    # Therefore these classes include all, and only, equal-price maps.
    keys = []
    for origin in range(n):
        keys.append(tuple(sorted((min(i^origin,j^origin),max(i^origin,j^origin),c)
                                 for (i,j),c in weight.items())))
    classes = {}
    result = [None]*n
    for s,key in enumerate(keys):
        result[s] = classes.setdefault(key,[])
        result[s].append(s)
    return result


class Meter:
    def __init__(self,tree):
        self.tree = tree
        self.r = tree["rank"]
        self.n = n = 4**self.r
        x = np.arange(n)
        self.index = (x[:,None]^x[None,:]).astype(np.int32)
        self.full = (1<<n)-1
        self.memo = {}
        self.class_for = terminals(tree)
        self.nodes = []
        for nd in tree["nodes"]:
            bits = int(nd["family"],16)
            self.nodes.append((bits.bit_count(),bits.bit_length()-1,
                               [i for i in nd.get("next",[]) if i is not None]))
        self.reference = self.read(0)[0]

    def read(self,marked):
        if marked in self.memo:
            return self.memo[marked]
        check(0<=marked<=self.full,"Invalid task")
        vector = np.unpackbits(np.frombuffer(marked.to_bytes(self.n//8,"little"),np.uint8),
                               bitorder="little")
        labels = [int.from_bytes(row,"little") for row in np.packbits(
                  vector[self.index],axis=1,bitorder="little")]
        outcome = [None]*len(self.nodes)
        costs = []
        for i in reversed(range(len(outcome))):
            size,last,children = self.nodes[i]
            if not children:
                check(size==1,"Underspecified terminal")
                one = labels[last//2]^(self.full if last%2 else 0)
                outcome[i] = (self.full^one,one)
                continue
            zero = one = 0
            for j in children:
                zero |= outcome[j][0]
                one |= outcome[j][1]
            outcome[i] = zero,one
            # Every node that has both answers must be visited.
            # Every single-answer subtree is free of further charges.
            costs.append((size,(zero&one).to_bytes(self.n//8,"little")))
        indicators = np.unpackbits(np.frombuffer(b"".join(u for _,u in costs),np.uint8),
                                   bitorder="little").reshape(len(costs),self.n)
        totals = np.asarray([s for s,_ in costs],dtype=np.int64)@indicators
        self.memo[marked] = totals.tolist()
        return self.memo[marked]

    def check_affine(self):
        # For each character, check that the translation acts by a
        # global bit flip. On this basis, arbitrary affine bundles
        # have exactly the same stop decisions at every node.
        for axis in range(2*self.r):
            y = np.arange(self.n)>>axis&1
            check(np.array_equal(y[self.index],y[:,None]^y[None,:]),"Translation failed")
            check(len(set(self.read(boolean(self.r,[(0,axis,axis)]))))==1,"Affine drift")
        return 2*self.n

    def price(self,program):
        return self.read(boolean(self.r,program))
