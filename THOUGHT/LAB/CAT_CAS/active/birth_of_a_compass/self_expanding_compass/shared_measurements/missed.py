"""Find a shortest obstruction in every rejected clock partition.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when another measurement enables a smaller message
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact binary side information in synthetic sender tasks
"""
from collections import Counter, defaultdict, deque
from itertools import pairwise
import subprocess
import sys

from clock_return import (PLACE, POLICY, bipartite, check, clock_rows, graph,
                          programs, recover)
from share_base import digest

SEAL = "8913f239746a3f3087ca449e2a0aac7330c2f93ad486bdc6a90cdd48a7c3bfa8"
SCORE = "d11c12584a370b8ae751f90b86798289953bd11e24c79beb118242cda73c1f2b"


def shortest(edges,partition):
    # The parity double cover returns to the opposite copy on odd closed walks.
    options = []
    for bit in (0,1):
        adj = defaultdict(set)
        for (x,y),values in edges.items():
            if any(partition[v]==bit for v in values):
                adj[x].add(y)
                adj[y].add(x)
        for origin in sorted(adj):
            seen = {(origin,0)}
            q = deque([(origin,)])
            while q:
                path = q.popleft()
                a = path[-1]
                if a==origin and len(path)%2==0:
                    options.append((len(path)-1,path,bit))
                    break
                for other in sorted(adj[a]):
                    state = (other,len(path)%2)
                    if state not in seen:
                        q.append(path+(other,))
                        seen.add(state)
    if not options:
        return None
    size,path,bit = min(options)
    choices = [min(u for u in edges[tuple(sorted([a,b]))] if partition[u]==bit)
               for a,b in pairwise(path)]
    check(size%2 and len(set(path))==size and path[0]==path[-1],"Invalid cycle")
    return size,path,bit,choices


def diagnose():
    _,clauses,_ = recover(POLICY)
    feasible = []
    for lag in (1,2,3,5):
        rows = sorted(set(clock_rows(lag)))
        edges = graph(rows)
        levels = sorted({x[1] for x,g,y in rows})
        missed = Counter()
        good = set()
        first = None
        for partition,admitted in programs(edges,levels,clauses):
            cycle = shortest(edges,partition)
            check((cycle is None)==bipartite(rows,partition),"Walk disagreement")
            ones = tuple(u for u,v in partition.items() if v)
            if cycle is None:
                good.add(ones)
            elif admitted:
                missed[cycle[0]] += 1
                first = first or (ones,cycle)
        print(lag,len(good),dict(missed),first,flush=True)
        feasible.append(good)
    common = set.intersection(*feasible)
    print("Common binary tests",len(common),sorted(common)[:3])


if __name__=="__main__":
    check(sys.argv[1:] in ([],["check"]), "Use check or no arguments")
    if len(sys.argv)>1:
        for name,key in (("clocks.holo",SEAL),("clock_scores.json",SCORE)):
            check(digest((PLACE/name).read_bytes())==key, "Changed "+name)
        for args in (["seal","check"],["score","check",SEAL]):
            subprocess.run([sys.executable,"-B","-s","clock_return.py",*args],cwd=PLACE,check=True)
    diagnose()
