"""Synthesise a rewriting program by proposing tests, then asking a tiny simulator.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from collections import Counter,defaultdict
from random import Random
from itertools import combinations
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from search61 import Book,common,offer,summary


def oracle(game):
    # Physical forward simulator. No inverse rules or named support supplied.
    n,atoms,seen,goal,y,depth = game
    for k in range(depth+1):
        predictions = set()
        for chosen in combinations(atoms,k):
            effect = 0
            for j in range(n):
                phase = 1
                for a in chosen:
                    if a&(1<<j):
                        phase *= -1
                if phase<0:
                    effect |= 1<<j
            if effect&seen==y:
                predictions.add(effect&goal)
        if predictions:
            return k,tuple(sorted(predictions))
    return None


def generate(rng):
    n = rng.randint(3,6)
    atoms = tuple(rng.sample(range(1,1<<n),rng.randint(2,6)))
    seen = rng.randint(1,(1<<n)-2)
    goal = ((1<<n)-1)^seen
    depth = rng.randint(1,3)
    y = rng.randint(1,seen)&seen
    if not y:
        y = seen
    return n,atoms,seen,goal,y,depth


def learn():
    rng = Random(61407001)
    candidates = list(range(4096))
    log = []
    work = Counter()
    pool = [generate(rng) for _ in range(200)]
    while pool:
        # Ask the experiment with the smallest worst-case surviving set.
        # A window of candidate experiments keeps the teaching bill finite.
        top = None
        for game in pool[:(8 if len(candidates)>1000 else 48)]:
            n,atoms,seen,goal,y,depth = game
            book = Book(atoms,n,work)
            partition = defaultdict(list)
            for code in candidates:
                reply = book.solve(seen,goal,y,depth,code,work)
                partition[reply].append(code)
            work["simulations"] += len(candidates)
            loss = max(map(len,partition.values()))
            if loss<len(candidates) and (top is None or loss<top[0]):
                top = loss,game,partition
        if not top:
            pool = pool[48:]
            continue
        worst,game,part = top
        answer = oracle(game)
        prior = len(candidates)
        candidates = part[answer]
        assert candidates
        log.append([game,answer,prior,worst,len(candidates)])
        pool.remove(game)
    # Among observational ties, choose the least work on new unlabeled games.
    costs = {code:Counter() for code in candidates}
    for _ in range(128):
        n,atoms,seen,goal,y,depth = generate(rng)
        for code in candidates:
            book = Book(atoms,n,costs[code])
            book.solve(seen,goal,y,depth,code,costs[code])
    code = min(candidates,key=lambda z:(sum(costs[z].values()),z))
    return dict(classifiers=candidates,costs=costs,questions=log,work=work,program=code)


def choose(code):
    # Try every decision rule on hidden, noisy, ordered sensor puzzles.
    # Only the forward simulator grades a release. No real calendar here.
    rng = Random(61407002)
    stats = [Counter() for _ in range(16)]
    work = Counter()
    for _ in range(192):
        n = rng.randrange(10,23)
        atoms = tuple(rng.sample(range(1,1<<n),rng.randint(4,10)))
        goal = 7<<(n-3)
        cap = rng.randint(3,n-4)
        live = (1<<(n-3))-1
        physical = [1]*n
        for a in rng.sample(atoms,rng.randint(1,2)):
            for t in range(n):
                if a>>t&1:
                    physical[t] *= -1
        truth = sum(1<<j for j,v in enumerate(physical) if v<0)
        hits = truth&live
        if not hits:
            continue
        seed = hits&-hits
        initial = seed|(seed-1)
        ok = rng.randrange(1<<n)|rng.randrange(1<<n)
        for rule,r in enumerate(stats):
            seen = initial
            left = live&~initial
            paid = 0
            book = Book(atoms,n,work)
            while True:
                ans = book.solve(seen,left|goal,seen&truth,2,code,work)
                todo = offer(ans,goal,left,rule,work)
                if not todo or paid==cap:
                    break
                bit = todo&-todo
                left &= -(bit<<1)
                if bit&ok:
                    seen |= bit
                paid += 1
            pred = common(summary(ans,goal))
            r.update(n=1,hit=int(pred==truth&goal),wrong=int(pred is not None and pred!=truth&goal),paid=paid)
    def value(r):
        return 4*r["hit"]-8*r["wrong"],-r["paid"]
    winner = max(range(16),key=lambda z:value(stats[z]))
    return winner,stats,work


if __name__=="__main__":
    if sys.stdin.read().strip()!="[]":
        raise ValueError("no answer files")
    study = learn()
    rule,history,bill = choose(study["program"])
    study.update(rule=rule,selection=history,selection_work=bill,code=study["program"]|(rule<<12))
    print(json.dumps(study))
