"""Invent an instrument by finding and breaking symmetric pairs in tiny games.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic calibration families, inherited program, public wiring and paid relative observations
VERIFICATION INPUTS: all compatible paths, unseen topologies, reflected frames, measured work and alternative instruments
CARRIER: catalytic_tape
REPRO: python -B run63.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire new measurement laws and choose instruments before planning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary probes, bounded sparse interventions and controllable phase
"""
from collections import Counter
from itertools import combinations_with_replacement,product
import json
import sys


def programs():
    # One optional timed operation at any one of four contacts.
    for mix in combinations_with_replacement((1,2,3),3):
        yield mix,(0,)*4
        for j in range(4):
            for amount in range(1,5):
                yield mix,tuple(amount if t==j else 0 for t in range(4))


def profile(program):
    a,b = program
    return [sum(i*j for i,j in zip(bits,a))%4 for bits in product((0,1),repeat=3)]


def signature(counts,b):
    diffs = tuple((4*(v-counts[0])+b[j]-b[0])%16 for j,v in enumerate(counts) if j)
    return min(diffs,tuple(-v%16 for v in diffs))


def evaluate(program,work):
    # Four disjoint three-place contacts. Compress the 2^12 possible
    # inputs by multiplicity. No graph, search tree or truth label.
    a,b = program
    freq = Counter(profile(program))
    scores = []
    for n in (2,3,4):
        groups = Counter()
        for word in product(freq,repeat=n):
            size = 1
            for v in word:
                size *= freq[v]
            groups[signature(word,b)] += size
            work["tuples"] += 1
        if sum(groups.values())!=8**n:
            raise AssertionError("multiplicity")
        scores.append((sum(v*(v-1)//2 for v in groups.values()),max(groups.values()),len(groups)))
    work.update(programs=1,site_terms=24)
    return scores


def staircase(choices,results):
    # Retain actual collisions cured along the way. Candidate changes
    # are useful only when they reduce total ambiguity over the family.
    labels = {}
    path = []
    for index in choices:
        a,b = programs_list[index]
        table = profile((a,b))
        step = dict(code=index,score=results[index],witness=None)
        current = {}
        for w in product(range(8),repeat=2):
            reply = signature(tuple(table[j] for j in w),b)
            current[w] = reply
            if labels and step["witness"] is None:
                for v in current:
                    if labels[v]==labels[w] and current[v]!=reply:
                        step["witness"] = [v,w]
                        break
        labels = current
        path.append(step)
    return path


programs_list = list(programs())


def study():
    work = Counter()
    results = [evaluate(p,work) for p in programs_list]
    def key(i):
        mix,bias = programs_list[i]
        return (tuple((c,w) for c,w,_ in reversed(results[i])),
                sum(x!=1 for x in mix)+sum(map(bool,bias)),sum(bias),sum(mix),i)
    best = min(range(len(programs_list)),key=key)
    choices = [0]
    for j in range(1,len(programs_list)):
        if key(j)<key(choices[-1]):
            choices.append(j)
    return dict(code=best,program=programs_list[best],history=staircase(choices,results),
                baseline=results[0],result=results[best],scores=results,cost=work)


if __name__=="__main__":
    if sys.stdin.read().strip()!="[]":
        raise ValueError("empty calibration only")
    print(json.dumps(study()))
