"""An examiner constructs menus that defeat the current rule. No offered calendar or law.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
import json
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from grammar59 import EDGES,compress,expand,fields,BOOK,BANK


def reply(word,edge,x,work):
    a,b = edge
    work["move"] += 7
    if word[a] not in (0,x) or word[b] not in (0,x):
        return None
    updated = list(word)
    updated[a] = updated[b] = x
    return tuple(updated)


def survive(word,options,remaining,work):
    # The environment chooses a consistent sign after seeing the question.
    # The examiner may condition the next question on that sign.
    work["node"] += 2
    if word is None:
        return False
    if not remaining:
        return True
    for question in options:
        work["look"] += 1
        if not any(survive(reply(word,question,x,work),(),0,work) for x in (-1,1)):
            return False
    return True


def experiment(mask,work):
    pool = [e for i,e in enumerate(EDGES) if mask>>i&1]
    work["menu"] += 24
    start = (1,-1,0,0,0,0)
    response = [survive(reply(start,(2,3),x,work),pool,1,work) for x in (-1,1)]
    return not any(response)


def maxima(terms,work):
    # Dualize the accepted clauses. Generate maximal menus the current
    # learner calls insufficient. This function sees no outcomes.
    roots = {255}
    for t in terms:
        next_set = set()
        for r in sorted(roots):
            work["propose"] += 3+len(roots).bit_length()
            if t&r==t:
                next_set.update(r^(1<<i) for i in range(8) if t>>i&1)
                work["propose"] += 8*5
            else:
                next_set.add(r)
        roots = {r for r in next_set if not any(r!=s and r&s==r for s in next_set)}
        work["propose"] += 4*len(next_set)**2
    return sorted(roots,key=lambda r:(-r.bit_count(),r))


def fit():
    work = Counter()
    query = {}
    events = []
    def probe(mask):
        work["lookup"] += 2
        if mask not in query:
            answer = experiment(mask,work)
            query[mask] = answer
            events.append([mask,int(answer)])
        return query[mask]
    learned = []
    path = []
    while True:
        candidates = maxima(learned,work)
        champion = next((r for r in candidates if probe(r)),None)
        if champion is None:
            break
        # Remove options until every remaining option matters.
        r = champion
        for j in range(8):
            work["shrink"] += 4
            if r>>j&1 and probe(r^(1<<j)):
                r ^= 1<<j
        learned.append(r)
        path.append([champion,r,len(events)])
    program = compress(learned)
    work["encode"] += 8*len(learned)+4*len(BANK)+5*len(BOOK)
    return dict(events=events,path=path,exhausted=candidates,
                terms=expand(program),relations=fields(program),program=program,work=work)


if __name__=="__main__":
    if json.load(sys.stdin)!=[]:
        raise ValueError("foreign input")
    print(json.dumps(fit()))
