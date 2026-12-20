"""Post-run diagnostic. Separate a false prediction from identifying the input.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run80.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, challenge exclusions and locate counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from grade80 import HERE,scene,check,outcome,Counter,json,direct79,ARMS
from itertools import combinations


def edges(seen):
    return {(j,a^b) for a,b in combinations(seen,2) if (a^b).bit_count()==1
            for j in range(6) if seen[a][j]!=seen[b][j]}


def fits(seen,j):
    return [m for m,_ in direct79.project(list(seen.items()),j)]


def verify_choice(seen,eligible,log,t):
    # Exhaustively reconstruct rankings from projection dictionaries.
    u = [sum(1<<i for i in range(8) if any(m>>i&1 for m in ms))
         for ms in [fits(seen,j) for j in range(6)]]
    allowed = set(eligible)
    best = -1
    for x in eligible:
        if x in seen:
            continue
        legal = []
        for a in seen:
            d = (x^a).bit_count()
            if d>2**(3-t):
                continue
            if all(((x&((1<<k)-1))|(a>>k<<k)) in allowed for k in range(1,8)):
                legal.append((d,a))
        claims = []
        for j,mask in enumerate(u):
            match = [(d,a) for d,a in legal if a&mask==x&mask]
            if match:
                d,a = min(match)
                claims.append([j,d,a,seen[a][j],mask])
        score = sum(v[1] for v in claims)
        if score>best:
            best,chosen,expected = score,x,claims
    check(log[t]["x"]==chosen and expected==log[t]["claims"])


def validate(log,seen,eligible,c):
    t = 0
    while t<len(log):
        e = log[t]
        check("midpoint" not in e)
        verify_choice(seen,eligible,log,t)
        x = e["x"]
        broken = [(j,d,a,u) for j,d,a,y,u in e["claims"] if y!=e["reply"][j]]
        seen[x] = e["reply"]
        t += 1
        if not broken:
            continue
        j,d,a,u = broken[0]
        _,p,q = e["witness"]
        bit = p^q
        c["already_forced_by_challenge"] += all(m&bit for m in fits(seen,j))
        chain = [a]
        for i in range(8):
            if (a^x)>>i&1:
                chain.append(chain[-1]^(1<<i))
        check(len(chain)==d+1 and chain[-1]==x and set(chain)<=set(eligible))
        spent = 0
        while len(chain)>2:
            mid = (len(chain)-1)//2
            v = chain[mid]
            if v not in seen:
                check(log[t].get("midpoint") and log[t]["x"]==v)
                seen[v]=log[t]["reply"]
                t += 1
                spent += 1
            chain = chain[mid:] if seen[v][j]==seen[chain[0]][j] else chain[:mid+1]
        check(chain==[p,q] and spent<=(d-1).bit_length() and not bit&u)
        check(all(m&bit for m in fits(seen,j)))
        c["paid"]+=spent
        c["verified"]+=1


for name,cases in json.loads((HERE/"traces80.json").read_bytes()).items():
    c = Counter()
    for case in cases:
        world,order = scene(case["seed"])
        initial = {x:world[x] for x in order[:16]}
        possible = {(j,1<<k) for j in range(6) for k in range(8)
                    if all(not m&(1<<k) for m in fits(initial,j))}
        validate(case["logs"]["local"],initial.copy(),order[:192],c)
        score = {}
        for arm in ARMS:
            seen = initial.copy()
            for e in case["logs"][arm]:
                seen[e["x"]]=e["reply"]
            c[arm+"_initially_omitted_edges"]+=len(edges(seen)&possible)
            score[arm]=sum(outcome(list(seen.items()),order,world,Counter()))
        c["local_beats_plain"]+=score["local"]>score["plain"]
        c["local_loses_plain"]+=score["local"]<score["plain"]
    print(name,dict(c))
