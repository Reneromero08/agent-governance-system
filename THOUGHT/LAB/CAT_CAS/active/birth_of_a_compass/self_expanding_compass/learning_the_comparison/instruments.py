"""Recover behaviorally tied search procedures and instrument them before menu construction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to compare discovery procedures through trials selected by disagreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/"beyond_calibration"
sys.path.insert(0,str(OLD))
from bank_memory import reopen as previous
from reader_bank import (Search,abstain,check,digest,ident,plan,programs,realize,start)
from menu_operations import primitives,value

PARENT = "3c2dfe95bd6f239e66b5777391c76c11300ec04ba77833d6c5775f687a8ed1ab"
FIELDS = ("slots","distinct","aliases","world_balance","context_balance","constant_in_cell")
LIMITS = (0,1,2,3)
ATOMS = [(i,j) for i in range(10) for j in range(10) if i!=j and min(i,j)<6]


@lru_cache(None)
def parent():
    return previous(PARENT)


def expand(p):
    if p["kind"]=="defer":
        return ["defer",p["reason"]]
    return [p["anchor"],[[op,p["bank"][a],p["bank"][b]] for op,a,b in p["action"]]]


@lru_cache(None)
def diagnose():
    data,active = parent()
    results = data["totals"][1:]
    score = lambda r:(-r[0],r[1],r[2])
    top = min(map(score,results))
    tied = [j for j,v in enumerate(results) if score(v)==top]
    check(active in tied,"Old reader lost")
    costs,trace = {},{}
    for j in tied:
        picks = [row["choices"][j+1] for row in data["evidence"]]
        trace[str(j)] = ident([expand(p) for p in picks])
        costs[str(j)] = [len(p.get("bank",[])) for p in picks]
    trigger = len(set(trace.values()))==1 and len(set(map(sum,costs.values())))>1
    least = min(tied,key=lambda j:sum(costs[str(j)]))
    return dict(incumbent=active,family=tied,trigger=trigger,amounts=costs,trace=trace,
                smallest=least,loss=top)


class Instrument:
    def __init__(self,w,capacity):
        self.reader = Search(w)
        self.reader.enumerate()
        self.capacity = capacity
        self.w = w
        self.cache = {}

    def describe(self,j):
        order,required,_ = programs()[j]
        if (order,required) not in self.cache:
            flags = sum(1<<k for k in required)
            groups = {}
            duplicates = 0
            for m,key,ok in self.reader.table:
                if m.bit_count()>order:
                    break
                if key and ok&flags==flags:
                    if key in groups:
                        duplicates += 1
                    else:
                        groups[key] = ok
            totals = [sum(v>>k&1 for v in groups.values()) for k in self.reader.laws]
            self.cache[order,required] = (self.capacity,len(groups),duplicates,*totals)
        return self.cache[order,required]

    def launch(self,j):
        cap,size,aliases,*_ = self.describe(j)
        order,_,veto = programs()[j]
        if size>cap and not (aliases and veto):
            return abstain("overflow",distinct=size,aliases=aliases,
                           products=sum(m.bit_count()<=order for m,_,_ in self.reader.table))
        result = self.reader.try_program(programs()[j])
        check(size==result["distinct"] and aliases==result["aliases"] and
              len(result.get("bank",[]))<=cap,"Invalid pretrial descriptor")
        return result


def predicate(term,row):
    values = tuple(row)+LIMITS
    return all(values[ATOMS[i][0]]<=values[ATOMS[i][1]] for i in term)


def names(term):
    keys = FIELDS+tuple(str(k) for k in LIMITS)
    return [keys[ATOMS[i][0]]+" <= "+keys[ATOMS[i][1]] for i in term]


def hypotheses(rows):
    # Share truth vectors for efficient active selection. Keep every
    # formula intact, including longer ones explaining the same data.
    full = (1<<len(rows))-1
    bits = [sum(int(predicate([i],r))<<k for k,r in enumerate(rows)) for i in range(len(ATOMS))]
    groups = {}
    for length in range(4):
        for term in combinations(range(len(bits)),length):
            key = full
            for i in term:
                key &= bits[i]
            groups.setdefault(key,[]).append(term)
    return groups


def posterior(groups,known,success):
    losses = {k:((k^success)&known).bit_count() for k in groups}
    error = min(losses.values())
    masks = [k for k in groups if losses[k]==error]
    size = min(len(groups[k][0]) for k in masks)
    best = [f for k in masks for f in groups[k] if len(f)==size]
    return masks,sorted(best),error


def select(universe,terms,rows):
    votes = [sum(predicate(term,rows[j]) for term in terms) for j in universe]
    return universe[votes.index(max(votes))],votes
