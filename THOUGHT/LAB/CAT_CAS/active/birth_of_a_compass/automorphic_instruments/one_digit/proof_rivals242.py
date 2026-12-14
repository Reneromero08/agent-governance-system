"""Check the learned classes against the encoder and a second distance solver.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh discover242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer the geometry of packet collisions from a failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import Counter
from heapq import heappush, heappop
from itertools import combinations
from math import inf

from match240 import messages, P as CODEBOOK
from peel227 import need
from rivals242 import LINKS, PAIRS, P, diameter, orbit, price


def symbol(a, channel="split"):
    p,u = a
    return messages(p,(u,))[channel]


def reduced(pair, truth, setting):
    """Eliminate the rival values by interval intersection.

    Nodes 0..2 are true scalars, 3..5 x reports and 6..14 packets.
    Compute numeric distances directly, with no symbolic path handling.
    """
    e,h,b = setting
    g = [[] for _ in range(15)]

    def edge(i,j,d):
        g[i].append((j,d))
        g[j].append((i,d))

    for p,u in pair:
        for i,j in enumerate(P[p]):
            edge(i+3,6+3*j+P[u][j],h+b)
    p,u = truth
    for i,j in enumerate(P[p]):
        edge(i,3+i,h)
        edge(i,6+3*j+P[u][j],b)

    longest = 0
    for i in (0,1):
        d = [inf]*len(g)
        d[i] = 0
        q = [(0,i)]
        while q:
            cost,v = heappop(q)
            if cost==d[v]:
                for w,size in g[v]:
                    if cost+size<d[w]:
                        d[w] = cost+size
                        heappush(q,(cost+size,w))
        longest = max(longest,*d[:3])
    return longest+2*e


def relation(truth, pair):
    # Grading vocabulary only. The model has no encoder or error radii.
    left,right = pair
    need(symbol(left)==symbol(right),"Different messages")
    if symbol(truth)==symbol(left):
        return "sent"
    if truth[1]==left[1]:
        return "same_order"
    return "changed_order"


def audit(model, widths):
    need(P==CODEBOOK,"Permutation indexing")
    classes = {link:n for n,group in enumerate(model["groups"]) for link in group}
    edges = {pair:entry["formula"] for entry in model["profiles"] for pair in entry["pairs"]}
    expected = {p for p in PAIRS if symbol(p[0])==symbol(p[1])}
    need(set(classes)==set(LINKS) and set(edges)==expected==
         {p for p in PAIRS if classes[p[0]]==classes[p[1]]},"Incomplete equality model")
    need(all(orbit(pair)==expected for pair in expected),"Dependence on example")
    # Probe the entire orbit under changes of the concealed assignment.
    names,counts = {},Counter()
    settings = (widths, (0,1,1), (1,1,8), (1,8,1), (4,0,3), (4,3,0))
    for origin in LINKS:
        for pair in edges:
            f = diameter(pair,origin)
            names.setdefault(f,set()).add(relation(origin,pair))
            counts[f] += 1
            for setting in settings:
                need(price(f,setting)==reduced(pair,origin,setting),"Distance mismatch")
    need(set(names)==set(edges.values()) and all(len(v)==1 for v in names.values()),
         "Unresolved or mixed classes")
    labels = {next(iter(v)):f for f,v in names.items()}
    need(len(labels)==len(names),"Several profiles per grade")
    costs = {name:price(f,widths) for name,f in labels.items()}
    masked = {diameter(pair,None) for pair in edges}
    # Negative control. Deleting a bit gives a different instrument. The
    # example still fits, but extra collisions can leave a wave unbounded.
    yonly = {p for p in PAIRS if symbol(p[0],"first")==symbol(p[1],"first")}
    unbounded = sum(price(diameter(pair,LINKS[0]),widths)==inf for pair in yonly)
    need(expected<yonly and unbounded>0,"Insensitive to deleting a bit")
    proof = dict(pairs=len(PAIRS),positives=len(edges),examples_recovering_orbit=len(expected),
                 groups=len(model["groups"]),control_without_renaming=1,
                 settings=settings,comparisons=len(settings)*sum(counts.values()),
                 relative_cases={k:counts[f] for k,f in labels.items()},profiles=labels,
                 masked_profiles=sorted(masked),masked_costs=sorted(price(f,widths) for f in masked),
                 bit_deleted=dict(pairs=len(yonly),missed=len(yonly-expected),unbounded=unbounded))
    return classes,edges,costs,proof
