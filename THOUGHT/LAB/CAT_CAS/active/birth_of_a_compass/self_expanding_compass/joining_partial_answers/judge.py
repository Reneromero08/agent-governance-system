"""Calculate true minimum costs independently of the search and audit the frozen predictions.

FRAME: readout
OFF-FRAME: independent evaluation of previously sealed minimum cost claims
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from math import comb
import json

import networkx as nx

from forge import ROOT,check,combine,parity
from worlds import build
from independent import Eliminate,algebra,translated_rows


def stamp(o):
    return sha256(json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def bounded(A,t,witness):
    check(0<len(witness)<=5 and len(set(witness))==len(witness),"Not a short witness")
    z = 0
    for j in witness:
        z ^= A[j]
    check(z==t,"Incorrect hidden construction")
    # Direct independent enumeration of the strictly shorter subsets.
    count = 0
    for k in range(1,len(witness)):
        for items in combinations(A,k):
            value = 0
            count += 1
            for v in items:
                value ^= v
            if value==t:
                return k,count
    return len(witness),count


def expected(i,j,task,record):
    problem,witness = build(i,j,task)
    check(stamp(problem)==record["source"],"Changed challenge")
    n,D,N,A = problem
    m = len(A)
    words,target = translated_rows(n,D,A,record["initial"])
    rank = Eliminate(words).rank()
    silent = record["moves"]
    S = record["responses"]
    check(record["dimensions"]==[0,m,rank,m-rank] and target and
          all(not parity(target,z) for z in N) and
          all(not parity(d,z) for d in D for z in N) and
          Eliminate(D).rank()+Eliminate(N).rank()==n-1,"Not a stable new bit")
    check(len(silent)==m-rank==Eliminate(silent).rank() and len(S)==m and
          combine(S,record["initial"])==record["target"] and
          Eliminate(S).rank()==rank and all(not combine(words,x) and not combine(S,x)
          for x in silent),"Damaged family")
    check([1<<len(silent),sum(1<<min(x,rank) for x in range(m))]==record["prices"],
          "Changed inherited model")
    name,fields,graph = task
    examined = 0
    if graph is not None:
        a,b = fields
        optimum = nx.shortest_path_length(graph,a,b)
    elif name=="bounded":
        optimum,examined = bounded(words,target,witness)
    else:
        optimum = algebra(words,target)
    check(0<optimum<=record["initial"].bit_count(),"Wrong starting point")
    def confirm(row,budget,slots):
        check(0<=row["visits"]<=budget and 0<=row["peak"]<=slots,"Resource breach")
        x = row["mask"]
        if x is not None:
            check(0<x<1<<m and combine(words,x)==target and
                  x.bit_count()==optimum,"Invalid minimum certificate")
        else:
            check(row["visits"]==budget,"Premature refusal")
    confirm(record["zero"],65536,0)
    for budget,level in record["plans"].items():
        limit = int(budget)
        slots = {4096:512,16384:2048,65536:4096}[limit]
        check(level["slots"]==slots,"Different storage")
        for name2,arm in level["arms"].items():
            confirm(arm,limit,slots)
            plan = arm["plan"]
            if plan["path"]=="prefix":
                a,b = plan["write"],plan["scan"]
                required = sum(comb(m,z) for z in range(1,a+1))
                total = required+sum(comb(m,z) for z in range(1,b+1))
                check(plan["reach"]==min(m,a+b) and total==plan["price"]<=limit and
                      required==plan["build"]<=slots,"Budget estimate drift")
                if optimum<=plan["reach"]:
                    check(arm["mask"] and arm["visits"]<=total,"Missed covered solution")
            else:
                check(plan["price"]==arm["visits"] and arm["mask"],"Exhaustive bill mismatch")
    return dict(group=name,minimum=optimum,initial=record["initial"].bit_count(),examined=examined)
