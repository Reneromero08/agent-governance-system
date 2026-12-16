"""Isolated learner. No source laws, meanings, labels or deployment answers.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B run77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
from base64 import b64decode
from itertools import combinations,product
from math import comb
from zlib import decompress
import json
import sys
import numpy as np


def canonical(values):
    ids = {}
    return [ids.setdefault(s,len(ids)) for s in values]


def evolve(near,program,once=False):
    # Every node starts with its own name. A two-input bit circuit
    # describes what one neighbor sends about each possible name.
    _,_,table,depth = program
    n = len(near)
    population = (1<<n)-1
    states = [1<<i for i in range(n)]
    active = []
    for i,flags in enumerate(near):
        messages = []
        for flag in (0,1):
            gate = (table>>(2*flag))&3
            if gate:
                messages.extend((int(j),gate) for j in np.flatnonzero(flags==flag) if i!=j)
        active.append(messages)
    for tick in range(n if depth and not once else 1):
        old = states
        states = old.copy()
        for i,edges in enumerate(active):
            for j,gate in edges:
                # gate 1 sends the complement, 2 the current state, 3 all.
                states[i] |= population^old[j] if gate==1 else old[j] if gate==2 else population
        if states==old:
            break
    return canonical(states),tick+1


def name(dist,f,program,once=False):
    a,b,_,_ = program
    return evolve(dist<=a*f+(b-1),program,once)


def train(examples):
    # Score only the consequences of emitting the names. Refuse to
    # separate two answers that share any actual training transcript.
    samples = []
    for readings,width,f in examples:
        clean = np.asarray(readings,dtype=np.int16)
        dist = np.bitwise_count(clean[:,None]^clean[None,:]).astype(np.int16)
        errors = [z for z in range(1<<width) if z.bit_count()<=f]
        transcripts = [[v^z for z in errors] for v in readings]
        samples.append((dist,f,transcripts))
    records = []
    for p in product(range(4),range(3),range(16),range(2)):
        bad = value = 0
        for dist,f,sets in samples:
            answer,_ = name(dist,f,p)
            seen = {}
            for code,possible in zip(answer,sets,strict=True):
                for y in possible:
                    if seen.setdefault(y,code)!=code:
                        bad += 1
            value += sum(i!=j for i,j in combinations(answer,2))
        records.append((bad,-value,p))
    records.sort()
    b,v,winner = records[0]
    tops = [p for u,t,p in records if (u,t)==(b,v)]
    return dict(program=winner,winners=tops,contradictions=b,won=-v,
                entries=len(records),safe=sum(a==0 for a,_,_ in records),
                next_score=next((-v for u,v,_ in records if u==0 and -v<-records[0][1]),None))


def minimal(need,width,f,program):
    # Ask the learned program on all two-identity restrictions.
    separates = []
    for d in range(width+1):
        pair = np.asarray([[0,d],[d,0]],dtype=np.int16)
        labels,_ = name(pair,f,program)
        separates.append(labels[0]!=labels[1])
    def good(mask):
        return all(separates[(mask&item).bit_count()] for item in need)
    greedy = (1<<width)-1
    for i in reversed(range(width)):
        if good(greedy^(1<<i)):
            greedy ^= 1<<i
    # All subsets up to the first success. Charge the search.
    tried = 0
    for k in range(width+1):
        for choice in combinations(range(width),k):
            mask = sum(1<<i for i in choice)
            tried += 1
            if good(mask):
                return mask,greedy,tried,separates
    return (1<<width)-1,greedy,tried,separates


def propose(data,program):
    n,width,f,blob = data
    info = np.frombuffer(decompress(b64decode(blob)),dtype="<u2").reshape(n,n)
    dist = np.bitwise_count(info).astype(np.int16)
    labels,ticks = name(dist,f,program)
    once,_ = name(dist,f,program,True)
    x = np.asarray(labels)
    need = list(map(int,np.unique(info[x[:,None]!=x[None,:]])))
    mask,greedy,cost,rule = minimal(need,width,f,program)
    # A direct challenge to the original objective, using only the
    # learned rule's two-target predictions. The grader constructs a
    # simultaneous reading independently, or refutes the challenge.
    proof = None
    for i in range(n):
        for j in range(i):
            if not rule[dist[i,j]]:
                proof = [i,j]
                break
        if proof:
            break
    return dict(question=labels,once=once,turns=ticks,keep=mask,greedy=greedy,
                tried=cost,rules=rule,constraints=len(need),challenge=proof)


def answer(question,possible):
    # A stable message must agree with every remaining explanation.
    result = {question[i] for i in possible}
    return next(iter(result)) if len(result)==1 else None


def execute(question,observations):
    return [answer(question,v) for v in observations]


if __name__=="__main__":
    for request in sys.stdin:
        op,args = json.loads(request)
        result = {"train":train,"propose":propose,"execute":execute}[op](*args)
        print(json.dumps(result,separators=(",",":")),flush=True)
