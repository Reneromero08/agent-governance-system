"""Fit a probe score using only a finite automaton and synthetic games.

FRAME: bridge
CONSTRUCTION INPUTS: inherited transition machine and phase gains, synthetic suffixes, anonymous families and legal triples
VERIFICATION INPUTS: every fault position including the reference, shifted frames, failed menus, work and rollback
CARRIER: catalytic_tape
REPRO: python -B run65.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a policy for correcting the observation that changes the meaning of all the others
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with one adversarial quarter-turn substitution
"""
from itertools import product
from random import Random
import json
import sys


def programs():
    return [(a,b,c,d,mode) for a,b,c,d in product(range(-1,2),repeat=4) for mode in range(2)]


def weight(program,q,t):
    a,b,c,d,_ = program
    return a+b*q+c*t+d*q*t


def census(table,q,t):
    # No privileged answer symbol. Compare with an arbitrary periodic prediction.
    counts = [0,0,0]
    for word in product(range(q),repeat=t):
        for start in (1,2):
            state = start
            for j,y in enumerate(word):
                state = table[state][int(y!=j%q)]
            counts[start] += int(state!=0)
    return counts[1:]


def play(table,program,q,k,menu):
    # No feasibility theorem, alphabet four or laboratory sensor here.
    # Score all branches, including the ones a greedy policy cannot separate.
    work = [0,0,0,0]
    def walk(active,t,actions):
        if not active:
            return
        if len({i for i,_,_ in active})<=1:
            work[0] += 1
            return
        if not t:
            work[1] += 1
            return
        def key(j):
            counts = [0]*q
            weight_now = weight(program,q,t-1)
            for i,delta,state in active:
                counts[(menu[i][j]+delta)%q] += weight_now if state==1 else 1
            work[2] += len(active)
            parts = (max(counts),sum(x*x for x in counts))
            return parts[::-1] if program[-1] else parts
        j = min(actions,key=key)
        rest = [r for r in actions if r!=j]
        work[3] += 1
        for y in range(q):
            live = []
            for i,delta,state in active:
                now = table[state][int((menu[i][j]+delta)%q!=y)]
                if now:
                    live.append((i,delta,now))
            walk(live,t-1,rest)
    walk([(i,d,2 if d else 1) for i in range(len(menu)) for d in range(q)],
         k,list(range(len(menu[0]))))
    return work


def teach(table):
    rows = [[q,t,*census(table,q,t)] for q in (2,3,5) for t in range(4)]
    candidates = [p for p in programs() if all(weight(p,q,t)==a-b for q,t,a,b in rows)]
    rng = Random(650103)
    games = [(q,k,[[rng.randrange(q) for _ in range(14)] for i in range(m)])
             for q,k,m in ((2,5,4),(3,4,6),(5,3,8),(5,4,23)) for _ in range(24)]
    ranks = []
    for p in candidates:
        results = [play(table,p,*g) for g in games]
        score = [sum(b>0 for a,b,c,d in results),sum(b for a,b,c,d in results),
                 sum(c for a,b,c,d in results),sum(d for a,b,c,d in results)]
        ranks.append((score,programs().index(p),p))
    if not ranks:
        raise ValueError("no program")
    _,opcode,best = min(ranks)
    return dict(training=rows,trajectories=sum(2*q**t for q,t,a,b in rows),
                transitions=sum(2*t*q**t for q,t,a,b in rows),
                hypotheses=len(programs()),games=len(games),scores=ranks,
                best=best,opcode=opcode,table=table)


if __name__=="__main__":
    print(json.dumps(teach(json.load(sys.stdin))))
