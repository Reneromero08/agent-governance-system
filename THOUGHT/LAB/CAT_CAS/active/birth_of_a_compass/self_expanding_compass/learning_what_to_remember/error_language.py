"""Infer a discrepancy language by exact consistency of unlabeled transcripts.

FRAME: bridge
CONSTRUCTION INPUTS: paid words, inherited prediction tables and the machine grammar
VERIFICATION INPUTS: literal worlds only after induction, separate from fitting
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from itertools import product
from collections import deque
from functools import lru_cache
from evidence import check
from sensor_program import predicted
from closure_rules import decide
from merge_language import permit


def step(p,state,bit):
    return p[2*(state-1)+bit] if state else 0


def state_after(p,mask,length):
    state = 1
    for i in range(length):
        state = step(p,state,(mask>>i)&1)
        if not state:
            break
    return state


def separates(p,r,down=False):
    # Breadth-first product exploration gives a shortest word in p
    # outside r, or proves inclusion for every length. In down mode
    # the second component may clear arbitrary discrepancies.
    queue = deque([(1,1,'','')])
    seen = set()
    letters = ((0,0),(1,1),(1,0)) if down else ((0,0),(1,1))
    while queue:
        a,b,u,v = queue.popleft()
        if not b:
            return u,v
        if (a,b) in seen:
            continue
        seen.add((a,b))
        for i,j in letters:
            x = step(p,a,i)
            if x:
                queue.append((x,step(r,b,j),u+str(i),v+str(j)))
    return None


@lru_cache(maxsize=1)
def grammar():
    bank = []
    for k in range(1,4):
        for spec in product(range(k+1),repeat=2*k):
            if not all(spec[::2]):
                continue
            # Number states by their order of first discovery.
            found = 1
            for j,t in enumerate(spec):
                if j//2>=found or t>found+1:
                    break
                found = max(found,t)
            else:
                if (found!=k or separates(spec,spec,True) or any(
                      not separates(spec,r) and not separates(r,spec) for r in bank)):
                    continue
                bank.append(spec)
    return tuple(bank)


def residuals(n,tables,log):
    # No access to a support, other than by enumerating all
    # nonempty sets and asking the inherited model for predictions.
    catalog = {}
    for d in tables:
        for s in range(1,1<<n):
            w = sum((z^predicted(d,s,q))<<i for i,(q,z) in enumerate(log))
            catalog.setdefault(w,[]).append((d,s))
    return catalog


def minimal(masks):
    # All admitted languages were verified downward closed.
    out = []
    for m in sorted(masks,key=lambda x:(x.bit_count(),x)):
        if not any(m&w==w for w in out):
            out.append(m)
    return out


def fit(reader,n,words):
    bank = grammar()
    survivors = list(bank)
    track = []
    elimination = []
    for i,log in enumerate(words):
        catalog = residuals(n,reader[20][:2],log)
        front = minimal(catalog)
        rigid = 0 in catalog or 0 in residuals(n,range(8),log)
        losses = [p for p in survivors if not any(state_after(p,b,len(log)) for b in front)]
        if losses:
            elimination.append((i,losses))
            survivors = [p for p in survivors if p not in losses]
        track.append((front,rigid,catalog))
    # Do not break an incomparable tie by arbitrary enumeration.
    least = [p for p in survivors if all(not separates(p,r) for r in survivors)]
    check(len(least)==1,'No unique least explanation')
    p = least[0]
    explanations = []
    for log,(front,rigid,catalog) in zip(words,track,strict=True):
        family = [(m,states) for m,states in sorted(catalog.items()) if state_after(p,m,len(log))]
        check(family,'Empty posterior')
        explanations.append((front,rigid,family))
    return list(p),dict(grammar=bank,survivors=survivors,eliminated=elimination,
                        families=explanations,stationary_lost=sum(not r for _,r,_ in track),
                        old_lost=sum(0 not in v for _,_,v in track))


@lru_cache(maxsize=128)
def schedules(p,length):
    # Generate only admissible temporal words. The construction
    # makes no assumption about how many errors are possible.
    v = [(0,1)]
    for j in range(length):
        v = [(m|(b<<j),step(p,state,b)) for m,state in v for b in (0,1) if step(p,state,b)]
    return tuple(v)


def interpret(reader,n,log):
    p = tuple(reader[22])
    branches = []
    candidates = set()
    checks = 0
    for errors,state in schedules(p,len(log)):
        clean = [(q,z^((errors>>i)&1)) for i,(q,z) in enumerate(log)]
        _,evidence,work = decide(reader,n,clean)
        checks += work
        if any(evidence):
            branches.append((errors,state,evidence))
            for part in evidence:
                candidates.update(part)
    records = [(0,1,0,s,0,0,0) for s in sorted(candidates)]
    answer = None
    if records and permit(reader[19],records[:1],records):
        answer = records[0][3]
    return answer,branches,checks
