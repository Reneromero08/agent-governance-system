"""Verify the entire signed stopping search and solve the one-bit optimum using its observed partitions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which lost distinctions to follow when individual omissions fail to diagnose a stalled schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with binary depth counters and independently checked observation budgets
"""
from functools import lru_cache

import numpy as np

from depth_model import check,digest,ident,search
from audit_extension import partitions
from pilot_effects import audit
from geometry import move


def marked(n,task):
    terms,affine = task
    def output(w):
        bit = (w&affine).bit_count()
        for i,j in terms:
            bit += (w//(1<<i)%2)*(w//(1<<j)%2)
        return bit%2
    return sum(output(w)<<w for w in range(n))


@lru_cache(None)
def actual(r,changed):
    return Meter(search(r,changed))


class Meter:
    def __init__(self,tree):
        partitions(tree)
        base,edges = audit(tree)
        n = self.n = 4**tree["rank"]
        self.tree = ident(tree["nodes"])
        self.maximum = tree["maximum"]
        self.base = base
        self.matches = ident([[[i,j],c] for i,j,c in edges])
        matching = {tuple(e) for e in edges}
        self.stable = [h for h in range(n) if all((min(a^h,b^h),max(a^h,b^h),w) in matching
                       for a,b,w in edges)]
        check(self.stable==[0,(1<<tree["rank"])//2],"Different stabilizer")
        self.labels = [min(w^z for z in self.stable) for w in range(n)]
        self.full = full = (1<<n)-1
        self.swaps = []
        d = 1
        while d<n:
            self.swaps.append((d,full//((1<<d)+1)))
            d *= 2
        self.nodes = []
        depths = [0]*len(tree["nodes"])
        for i,node in enumerate(tree["nodes"]):
            xs = int(node["family"],16)
            children = [j for j in node.get("next",[]) if j is not None]
            for child in children:
                check(child>i,"Expected forward edges")
                depths[child] = depths[i]+1
            self.nodes.append((depths[i],xs.bit_count(),xs.bit_length()-1,children))

    def traverse(self,f):
        # The ith bit in each word represents actual placement i.
        # Obtain all translated terminal labels by block swaps.
        full = self.full
        translated = [f]
        for d,mask in self.swaps:
            translated.extend([((z&mask)<<d)|((z>>d)&mask) for z in translated])
        events = np.zeros((self.maximum,self.n),dtype=np.uint16)
        fixed = np.zeros(self.maximum,dtype=np.uint16)
        state = [None]*len(self.nodes)
        for i in reversed(range(len(state))):
            depth,n,last,children = self.nodes[i]
            if not children:
                one = translated[last//2]^(full if last%2 else 0)
                state[i] = full^one,one
                continue
            zero = one = 0
            for j in children:
                a,b = state[j]
                zero |= a
                one |= b
            state[i] = zero,one
            # A family pays precisely when its descendants disagree.
            # Constant parents have only constant descendants.
            due = zero&one
            if due==full:
                fixed[depth] += n
            elif due:
                bits = np.unpackbits(np.frombuffer(due.to_bytes(self.n//8,"little"),np.uint8),
                                     bitorder="little")
                events[depth] += bits.astype(np.uint16)*n
        return events+fixed[:,None]

    def prices(self,f):
        return self.traverse(f).sum(axis=0).tolist()


def word(x):
    return int.from_bytes(np.packbits(x,bitorder="little"),"little")


@lru_cache(None)
def linear(n,mask):
    return sum(((i&mask).bit_count()%2)<<i for i in range(n))


def digit_bank(table,row):
    # Check the completeness of the compressed alphabet. Most
    # clock positions have exactly two counter values, yielding
    # one possible nonconstant digit function up to inversion.
    n = table.shape[1]
    full = (1<<n)-1
    found = {}
    readings = {}
    tested = 0
    low,high = table.min(axis=1),table.max(axis=1)
    for d in np.flatnonzero(low!=high).tolist():
        digits = table[d]
        lo,hi = int(low[d]),int(high[d])
        upper = digits==hi
        if np.all(upper|(digits==lo)):
            varied = lo^hi
            tested += varied.bit_count()
            first = (varied&-varied).bit_length()-1
            z = word(upper)
            digit = z if hi>>first&1 else full^z
            candidates = [(first,digit)]
        else:
            candidates = [(i,word(digits>>i&1)) for i in range((2*n).bit_length())]
            tested += sum(f not in (0,full) for i,f in candidates)
        for i,f in candidates:
            if f in (0,full):
                continue
            offset = f&1
            bits = f^(full if offset else 0)
            mask = sum((1<<k) for k in range(n.bit_length()-1) if bits>>(1<<k)&1)
            check(bits==linear(n,mask),"Nonlinear response")
            if mask not in found:
                found[mask] = [mask,d,i,offset]
                readings[mask] = (bits,f,d,i)
    check(list(found.values())==row["contrast"] and tested==row["count"],"Lost an option")
    return readings


def acquire(meter,data,items):
    public = data["public"]
    check(public["tree"]==meter.tree and public["pairs"]==meter.matches and
          public["base"]==meter.base and ident(meter.labels)==public["classes"] and
          public["reconstructed"]==data["spec"][1],"Bad model or reconstruction")
    result = []
    for job,row in zip(items,data["rows"],strict=True):
        trace = meter.traverse(marked(meter.n,job))
        check(np.all(trace.sum(axis=0)==row["price"]),"Nonconstant placement price")
        check(digest(trace.astype("<u2",copy=False).tobytes())==row["prediction"],
              "Unpredicted clock activity")
        result.append(digit_bank(trace,row))
    return result


def bits_needed(n):
    check(n>0 and not n&(n-1),"Not a binary quotient")
    return n.bit_length()-1


def exact(meter,access):
    # Dynamic program over actual origin-zero cells. For affine
    # observations every other cell is a translate, so the cell
    # alone determines the whole partition. Never use the student's
    # ranks, transitions, or obstruction predictions in this solver.
    partitions = {meter.full}
    unbounded = meter.full
    tested = 0
    sizes = []
    for menu in access:
        kernels = {meter.full^v[0] for v in menu.values()}
        if not kernels:
            continue
        for kernel in kernels:
            unbounded &= kernel
        tested += len(partitions)*len(kernels)
        # Measuring one arbitrary bit of a previously unused job
        # cannot worsen a partition. Dependent bits may be dropped.
        partitions = {state&event for state in partitions for event in kernels}
        sizes.append(len(partitions))
    cells = meter.n//min(u.bit_count() for u in partitions)
    return dict(strict=bits_needed(cells),total=bits_needed(meter.n//unbounded.bit_count()),
                states=sizes,tests=tested)


def observe(meter,readings,plan,single):
    # Route only the requested digits, copied through arbitrary
    # borrowed bytes, to the interpreter of conditional answers.
    width = meter.n//8
    check(len(plan)<=bits_needed(meter.n//2) and
          (not single or len(set(j for j,v in plan))==len(plan)),"Invalid allowance")
    raw = b"".join(readings[j][v][1].to_bytes(width,"little") for j,v in plan)
    delivered,receipt = move(raw)
    words = np.unpackbits(np.frombuffer(delivered,dtype=np.uint8),bitorder="little")
    words = words.reshape(len(plan),meter.n)
    labels = (1<<np.arange(len(plan)))@words
    groups = {}
    for s,v in enumerate(labels.tolist()):
        groups.setdefault(v,[]).append(s)
    cells = list(groups.values())
    check(all(meter.labels[s]==meter.labels[s^meter.stable[1]] and
              labels[s]==labels[s^meter.stable[1]] for s in range(meter.n)),
          "Exposed a forbidden sign")
    return cells,dict(rank=bits_needed(len(cells)),bits=len(plan),
                      extra=len(plan)-len({m for m,v in plan}),receipt=ident(receipt))
