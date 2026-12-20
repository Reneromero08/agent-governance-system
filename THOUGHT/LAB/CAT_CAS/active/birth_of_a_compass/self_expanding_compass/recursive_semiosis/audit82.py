"""Rebuild branch weights by adding observations to projected cell maps.

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, inherited calibration, goal, two local readings, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run82.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise action rankings after a failed experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from collections import Counter
from functools import lru_cache
from itertools import permutations
import json
from math import comb
from pathlib import Path
from grade80 import scene, check

HERE = Path(__file__).resolve().parent


def extension(world, seen, independent):
    x = seen[0]

    @lru_cache(None)
    def compatible(j):
        fits = []
        for m in range(1,256):
            if (m != 255 if independent else m.bit_count()>4):
                continue
            obs = {(z&m, world[z][j]) for z in seen}
            if len(obs)==len(dict(obs)):
                fits.append((m,dict(obs),280//comb(8,m.bit_count())))
        return fits

    @lru_cache(None)
    def mass(j,a,change,b,want):
        total = 0
        for m,obs,prior in compatible(j):
            cells = obs.copy()
            for i, bit in ((a,change),(b,want)):
                k = (x ^ (1<<i)) & m
                y = world[x][j] ^ bit
                if cells.setdefault(k,y)!=y:
                    break
            else:
                total += prior << (len(seen)+2-len(cells))
        return total
    def scale(j):
        return sum(prior << (len(seen)+2-len(obs)) for _,obs,prior in compatible(j))
    return mass, scale


def audit(name, start, size, n):
    traces = iter(json.loads((HERE/"traces82.json").read_text())[name])
    totals = Counter()
    for seed in range(start,start+size):
        w,order = scene(seed)
        x = order[0]
        neighbors = [x^(1<<i) for i in range(8)]
        seen = [z for z in order if z not in neighbors][:n]
        mass, scale = extension(w,seen,name=="null82")
        for t,g in permutations(range(6),2):
            row = next(traces)
            check(row[:3]==[seed,t,g])
            a,h,r,s,b,d0,d1,d3,positive = row[3:12]
            responses = [2*(w[z][t]!=w[x][t])+(w[z][g]!=w[x][g]) for z in neighbors]
            check(h==responses[a] and a not in (r,s,b,d0,d1,d3))
            d = {0:d0,1:d1,3:d3}.get(h,a)
            wins = [int(h==2 or responses[i]==2) for i in (r,s,b,d)]
            check(wins==row[-4:])
            totals.update(first=int(h==2),runner=wins[0],static=wins[1],
                          binary=wins[2],detail=wins[3])
            if name=="stress82":
                continue
            options = [i for i in range(8) if i!=a]
            joint = [{i:mass(t,a,k//2,i,1)*mass(g,a,k%2,i,0) for i in options}
                     for k in range(4)]
            check(s==max(options,key=lambda i:sum(v[i] for v in joint)))
            gap = 0
            for k,choice in ((0,d0),(1,d1),(3,d3)):
                check(joint[k][choice]==max(joint[k].values()))
                gap += joint[k][choice]-joint[k][b]
            totals["expected"] += gap/(scale(t)*scale(g))
            scores = {i:sum(joint[k][i] for k in (0,1,3)) for i in options}
            check(scores[b]==max(scores.values()) and positive==(gap>0))
            if seed==780001 and (t,g)==(0,1):
                print("witness",row,responses,"binary",scores,
                      "unchanged",joint[0])
        mass.cache_clear()
    check(next(traces,None) is None)
    recorded = json.loads((HERE/"counts82.json").read_text())[name]
    check(all(recorded[k]==v for k,v in totals.items()))
    print(name,totals,flush=True)


if __name__=="__main__":
    audit("six82",780000,256,6)
    audit("twelve82",781000,256,12)
    audit("null82",794000,64,6)
    audit("stress82",794000,64,6)
