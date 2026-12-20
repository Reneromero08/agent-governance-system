"""Replay from guard bits packed before generating any destination.

FRAME: bridge
CONSTRUCTION INPUTS: visible source rows, source action and feedback, then fresh state and changed goal, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run84.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer one failed intervention across states and roles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from itertools import permutations
import json
from random import Random
from reader82 import models, BITS
from reader83 import choose
from run84 import BANKS, HERE, check, scene, source


def pack():
    data = json.loads((HERE/"source84.json").read_text())
    fit = json.loads((HERE/"fit81.json").read_text())["full"]
    kept = []
    offset = 0
    for start in BANKS.values():
        for seed in range(start,start+256):
            w, order = scene(seed)
            rows = source(w,order)
            for pair,decision in zip(permutations(range(6),2),choose(rows,fit,False),strict=True):
                a,h = data[offset]
                offset += 1
                check(pair==decision[:2] and decision[-1][0]==a)
                if h!=2:
                    kept.append((seed,*pair,a,h%2))
    check(offset==len(data))
    return [r[:-1] for r in kept], bytes(sum(r[-1]<<j for j,r in enumerate(kept[i:i+8]))
                                          for i in range(0,len(kept),8))


def replay(context,bits):
    last = None
    for index,(seed,t,g,a) in enumerate(context):
        if seed!=last:
            last = seed
            world,order = scene(seed)
            rows = source(world,order)
            x,base = rows[0]
            distance = 3 if seed<785000 else 5
            z = next(y for y in order if (x^y).bit_count()==distance
                     and all((r^y).bit_count()>1 for r,_ in rows))
            observations = [(z,world[z])]+rows
            guards = [models(observations,j,False) for j in range(6)]
        options = [i for i in range(6) if i not in (t,g)]
        Random(seed*100+t*6+g).shuffle(options)
        k = options[0]
        bit = (bits[index//8]>>(index%8))&1
        # Only the shared lamp is observed at the old test point.
        extra = (x^(1<<a),{g:base[g]^bit})
        shared = models(observations+[extra],g,False)
        scores = [sum(w*q[i] for w,q in shared)*sum(w*(2-q[i]) for w,q in guards[k])
                  for i in BITS]
        yield scores.index(max(scores))


if __name__=="__main__":
    context,bits = pack()
    predicted = list(replay(context,bits))
    logs = json.loads((HERE/"traces84.json").read_text())
    check(predicted==[r[8][0] for name in BANKS for r in logs[name]])
    print(len(predicted),"exact matches,",len(bits),"bytes plus context")
