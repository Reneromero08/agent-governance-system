"""Check affine equivalence by physical rows and bound the minimum by independent searches.

FRAME: readout
OFF-FRAME: independent evaluation of frozen minimum cost claims
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, model the work of repairing expensive measurements and reuse the model on unfamiliar geometry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary sensor recipes and software network transfer
"""
from collections import deque
import networkx as nx

from search import check,combine,parity
from audit import Eliminate


def translated_rows(n,D,A,initial):
    # Gaussian elimination on the original measurement rows.
    # Cancel detector coordinates, including non-leading ones.
    detectors = Eliminate(D)
    def normal(x):
        for k in sorted(detectors.rows):
            if x&k:
                x ^= detectors.rows[k][0]
        return x
    inputs = [normal(a) for a in A]
    return inputs,normal(combine(A,initial))


def algebra(inputs,target):
    lift = Eliminate(inputs)
    if lift.rank()<=len(lift.free):
        # Queue each reachable signature once. Edges add one tap.
        queue = deque([(0,0)])
        seen = {0}
        while queue:
            x,d = queue.popleft()
            if x==target:
                return d
            for a in inputs:
                if (x^a) not in seen:
                    seen.add(x^a)
                    queue.append((x^a,d+1))
        raise ValueError("Unreachable target")
    residual,start = lift.reduce(target)
    check(residual==0,"Not in span")
    return min((start^combine(lift.free,i)).bit_count() for i in range(1<<len(lift.free)))


def audit(task,x,entry):
    n,D,N,A = x
    m = len(A)
    initial = entry["initial"]
    inputs,target = translated_rows(n,D,A,initial)
    rank = Eliminate(inputs).rank()
    check(entry["dimensions"]==[0,m,rank,m-rank],"Wrong dimensions")
    check(target and all(not parity(target,u) for u in N),"Not a stable new reading")
    check(Eliminate(D).rank()+Eliminate(N).rank()==n-1,"More than one direction")
    moves = entry["moves"]
    check(len(moves)==m-rank==Eliminate(moves).rank() and
          all(not combine(inputs,v) for v in moves),"Wrong transmitted family")
    compressed = entry["responses"]
    check(len(compressed)==m and Eliminate(compressed).rank()==rank
          and all(not combine(compressed,v) for v in moves)
          and combine(compressed,initial)==entry["target"],"Different family")
    # Count visited prefixes by independent rank. The table schedules
    # rank-increasing indices first and dependent indices last.
    expansions = sum(1<<min(j,rank) for j in range(m))
    check(entry["prices"]==[1<<len(moves),expansions],"Wrong extrapolation")
    name,a,b,obj = task
    exact = algebra(inputs,target) if name=="random" else nx.shortest_path_length(obj,a,b)
    check(initial.bit_count()>=exact>0,"Invalid reference")
    for label,(cost,mask) in entry["strategies"].items():
        if mask is not None:
            check(0<mask<1<<m and combine(inputs,mask)==target and mask.bit_count()==exact,
                  "Invalid cost or observation "+label)
    return exact
