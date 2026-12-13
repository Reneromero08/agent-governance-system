"""Audit the family of possible challenges and locate every missed opportunity.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to seek a counterexample to an inherited decision procedure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite catalogue rewiring and inherited phase programs in software
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/"choosing_procedures"))
from matched import pair

SELECTION = "1bbcc0a28f24eb517705f68b6d4f392eb38c0afe67305ce5e40263b445480149"
RESULTS = "eb622cb2381a4879c6cffef56515eadb51ee16f025752075e17a4fe2359812cb"


def checked(name,pin):
    raw = (BASE/name).read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("Changed "+name)
    return json.loads(raw)


def analyze(w):
    # Recover the partition straight from the two physical decks at
    # each address, up to interchanging the two names of a reply.
    n = len(w.roles)
    columns = [tuple(v==col[0] for v in col) for col in w.decks]
    if any(len(set(col))!=2 for col in w.decks):
        raise ValueError("Nonbinary deck")
    conflicts = [(i,j) for i,j in combinations(range(n),2)
                 if w.roles[i][0]==w.roles[j][0] and w.roles[i]!=w.roles[j]]
    all_pairs = (1<<len(conflicts))-1
    def bits(outcomes):
        return sum(1<<i for i,yes in enumerate(outcomes) if yes)
    split = [bits(c[i]!=c[j] for i,j in conflicts) for c in columns]
    left = [bits(c[i] for i,j in conflicts) for c in columns]
    def separated(rows):
        return (n*n-sum(k*k for k in Counter(rows).values()))//2
    a = [separated(c) for c in columns]
    p = [[separated(zip(c,d,strict=True)) for d in columns] for c in columns]
    def run(addresses):
        # After waiting, every residual conflict in each reply branch
        # must be removable with a single available cut on that branch.
        h = max(addresses,key=lambda k:split[k].bit_count())
        pending = all_pairs ^ split[h]
        adaptive = all(any(remaining & ~split[k]==0 for k in addresses)
                       for remaining in (pending & left[h],pending & ~left[h]))
        fixed = any(split[i]|split[j]==all_pairs for i,j in combinations(addresses,2))
        m = min(a[i] for i in addresses)
        z = min(p[i][j] for i,j in combinations(addresses,2))
        old = int(2*z>=3*m)
        won = [int(adaptive),int(fixed)]
        return old,won,int(won[1-old] and not won[old])
    return run


def audit():
    picks = checked("choices.holo",SELECTION)["geometry"]["coordinates"]["data"]
    result = checked("results.json",RESULTS)
    stats = []
    for level,dimensions in enumerate(((2,0),(6,7),(12,13))):
        totals = Counter()
        for i in range(64):
            seed = 811010000+10000*level+i
            pairwise = pair(seed,*dimensions)
            ref = [analyze(w) for w in pairwise]
            rng = Random(seed+33700000)
            actions = []
            for k,w in enumerate(pairwise):
                n = len(w.decks)
                for _ in range(24):
                    count = rng.randint(3,n+2)
                    actions.append([k,[rng.randrange(n) for _ in range(count)]])
            rng.shuffle(actions)
            prior = picks["rows"][level*64+i]
            current = result["groups"][level][i]
            if prior["seed"]!=seed or current["seed"]!=seed:
                raise ValueError("Mismatched challenge")
            all_results = [ref[k](addr) for k,addr in actions]
            for arm,j in prior["selected"].items():
                r = current["results"][arm]
                if prior["choices"][arm]!=actions[j] or all_results[j]!=(
                        r["choice"],r["won"],r["refutation"]):
                    raise ValueError("Independent outcome changed")
            useful = sum(s[2] for s in all_results)
            width = max(len(act[1]) for act in actions)
            longest = [j for j,act in enumerate(actions) if len(act[1])==width]
            totals.update(any_hit=int(useful>0),hits=useful,total=len(actions),
                          longest_first=all_results[longest[0]][2],
                          longest_possible=int(any(all_results[j][2] for j in longest)),
                          uninformative=sum(x==[0,0] for _,x,y in all_results))
        stats.append(dict(totals))
        print(level,dict(totals))
    return dict(choices=SELECTION,results=RESULTS,counts=stats)


if __name__=="__main__":
    if sys.argv[1:] not in (["record"],["check"]):
        raise ValueError("Use record or check")
    data = json.dumps(audit(),sort_keys=True,indent=2)+"\n"
    path = BASE/"ceiling.json"
    if sys.argv[1]=="record" and not path.exists():
        with path.open("x") as out:
            out.write(data)
    if path.read_text()!=data:
        raise ValueError("Changed diagnostic")
