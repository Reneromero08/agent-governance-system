"""Rank ordinary and subsequent openings without seeing a solution or label.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, anonymous row families, verified branch costs, public probes and previous openings
VERIFICATION INPUTS: new error channels, fixed references, all single faults, novel solutions, matched budgets and rollback
CARRIER: catalytic_tape
REPRO: python -B run68.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse equivalent branches and learn how to leave a solved pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from random import Random
from source68 import require
from rank67 import rank,hist,exclude
from fold68 import certify

DEFAULT = (0,0,3,3,2)
PILOT = (0,0,3,50,2)


def loss(first,n):
    memory = [0]*n
    last = 1
    total = first["work"]["visits"]
    for j,t in zip(first["tried"],first["ends"],strict=True):
        # One byte per physical handle, independent of gain.
        memory[j%n] += 1+((t-last)*3)//total
        last = t
    require(max(memory)<=8,"history")
    return memory


def reside(trace,n):
    memory = [0]*n
    for anchor in trace:
        memory[anchor] = min(255,memory[anchor]+4)
    return memory


def view(job,a,law):
    V = (job.raw-job.raw[:,a,None])%4
    forward = rank(hist(V),a,job.m,job.n,job.k-1)
    table = certify(V,law)
    return forward,table


def route(legal,n,h,program,variant,seed,failed=None,previous=None):
    exp,gain,*_ = program
    if variant in ("forward","wide","pilot","reciprocal"):
        require(failed is not None,"control")
        q = [j for j in legal if j not in exclude(failed)]
        if variant=="wide":
            return q
        return q[:12 if variant in ("pilot","reciprocal") else 3]
    if variant=="ban":
        return [j for j in legal if j<n and j!=previous][:12]
    if variant=="tabu":
        return [j for j in legal if j<n and not h[j]][:12]
    if variant=="random":
        q = [j for j in legal if j<n and not h[j]] if previous is not None else legal[:12]
        return Random(seed).sample(q,min(12,len(q)))
    if variant=="shuffled":
        h = h[:]
        Random(seed).shuffle(h)
    if variant=="blank":
        exp = 0
    if variant=="no_gain":
        gain = 0
    def preference(pair):
        i,j = pair
        return 4*i+exp*h[j%n]+4*gain*(j>=n)
    return [j for _,j in sorted(enumerate(legal),key=preference)[:12]]
