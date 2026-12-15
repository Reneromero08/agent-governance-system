"""From public binary probes to a certificate and an erasure-tolerant experiment.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: unseen fields, full compatible families, withheld phase shifts, absolute receipts and cost controls
CARRIER: catalytic_tape
REPRO: python -B run62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fields, bounded phase changes and explicitly priced collective measurements
"""
from collections import Counter
from functools import lru_cache
from random import Random
import numpy as np
from machine62 import field,rows,emit


def bits(v):
    while v:
        d = v&-v
        yield d.bit_length()-1
        v ^= d


def combine(vector,items):
    result = 0
    for j in bits(vector):
        result ^= items[j]
    return result


def replacement(rank,basis,seen,rng,count):
    # Pivot vectors and the missing units form a basis. Traverse
    # exactly its complement to the successful span without replacement.
    missing = [1<<i for i in range(rank) if i not in basis]
    live = [row for row,tag in basis.values()]
    size = ((1<<len(missing))-1)<<len(live)
    start = rng.randrange(size)
    for step in range(min(size,len(seen)+1)):
        i,j = divmod((step+start)%size,1<<len(live))
        key = combine(i+1,missing)^combine(j,live)
        count["draw"] += 1
        count["exchange"] += (i+1).bit_count()+j.bit_count()
        if key not in seen:
            return key


def reduce_word(row,space,cost):
    label = 0
    while row:
        j = row.bit_length()-1
        if j not in space:
            break
        item,tag = space[j]
        row ^= item
        label ^= tag
        cost["xor"] += 1
    return row,label


def insert(row,space,num,cost):
    v,parts = reduce_word(row,space,cost)
    if v:
        space[v.bit_length()-1] = v,parts^(1<<num)
    return bool(v)


def classical(m,k,labels=None):
    # Engineering comparator and independent test for sufficiency.
    f = field(m)
    x = np.arange(1,f.n+1,dtype=np.int64) if labels is None else labels
    out = []
    for j in range(k):
        out.extend(rows(f.exp[((2*j+1)*f.log[x])%f.n],m))
    return out


@lru_cache(None)
def certify(code,m,k):
    # No training feedback. Reindex by the actual first output only if
    # that output is bijective on the nonzero field elements.
    f = field(m)
    addresses = np.arange(1,f.n+1,dtype=np.int64)
    labels = addresses if code is None else next(f.words(code,1))
    if labels.min()==0 or not np.all(np.bincount(labels,minlength=f.n+1)[1:]==1):
        return None
    inverse = np.zeros(f.n+1,dtype=np.int64)
    inverse[labels] = addresses
    target = classical(m,k,labels)
    probes = target if code is None else emit(code,m,k)
    cost = Counter()
    selected = []
    basis = {}
    for mask in probes:
        if insert(mask,basis,len(selected),cost):
            selected.append(mask)
    read = []
    for mask in target:
        rem,vec = reduce_word(mask,basis,cost)
        if rem:
            return None
        read.append(vec)
    cost.update(formed=len(probes),rank=len(selected),source_sites=len(probes)*((1<<m)-1))
    return tuple(selected),tuple(read),dict(cost),inverse


def collect(plan,ask,limit,seed,mode="replace"):
    # A blank costs one. A new independent linear combination of masks
    # supplies the missing dimension without asking that mask again.
    if plan is None:
        return None,dict(refused=1)
    templates,read = plan[:2]
    rng = Random(seed)
    basis = {}
    successful = []
    answers = []
    count = Counter()
    rank = len(templates)
    seen = set()
    while len(basis)<rank:
        if count["paid"]>=limit:
            return None,dict(count)
        if count["paid"]<rank:
            key = 1<<count["paid"]
        elif mode=="retry":
            key = 1<<next(i for i in range(rank) if i not in basis)
        else:
            if mode=="once":
                return None,dict(count)
            key = replacement(rank,basis,seen,rng,count)
            if key is None:
                return None,dict(count)
        seen.add(key)
        probe = combine(key,templates)
        count.update(paid=1,touched=probe.bit_count(),mix=key.bit_count())
        v = ask(probe)
        if v is None:
            count["erased"] += 1
            continue
        if not insert(key,basis,len(answers),count):
            raise ValueError("dependent probe")
        successful.append(probe)
        answers.append(v)
    if len(basis)!=rank:
        raise ValueError("rank")
    decode = []
    for row in read:
        residual,coords = reduce_word(row,basis,count)
        if residual:
            raise ValueError("bad basis")
        decode.append(coords)
    return (successful,answers,decode),dict(count)
