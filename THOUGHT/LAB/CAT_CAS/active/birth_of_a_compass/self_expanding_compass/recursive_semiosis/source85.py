"""Fit previous histories, then pack memories before the next task exists.

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run85.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer cross-view identity before selecting failure memory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from itertools import permutations
from random import Random
import json
import sys
from source84 import source, choose, HERE, check, scene, save
from align85 import learn, COLS

PAIRS = list(permutations(COLS,2))
TRAIN = [p for p in PAIRS if p[0]//2==p[1]//2]
TEST = [p for p in PAIRS if p not in TRAIN]


def environment(b):
    rng = Random(850000+b)
    mapping = list(COLS)
    rng.shuffle(mapping)
    preferred = rng.randrange(2)
    return rng,mapping,preferred


def history(b):
    rng,mapping,preferred = environment(b)
    past, goals = [],[]
    for seed in range(786000+12*b,786004+12*b):
        w,order = scene(seed)
        past.append(([(x,w[x]) for x in order[:8]],
                     [(x,[w[x][i] for i in mapping]) for x in order[8:16]]))
    for _ in range(8):
        pair = rng.choice(TRAIN)
        r = preferred ^ int(rng.randrange(8)==0)
        goals.append((pair,mapping.index(pair[r])))
    return past,goals


def acquire():
    fit = json.loads((HERE/"fit81.json").read_text())["full"]
    blocks = []
    for b in range(64):
        past,goals = history(b)
        fits,unique = learn(past,goals)
        reverse,_ = learn([(s,[(x,y[::-1]) for x,y in d]) for s,d in past],
                          [(pair,5-j) for pair,j in goals])
        drift = unique and reverse[0] != [fits[0][0][::-1],fits[0][1]]
        _,truth,role = environment(b)
        records = []
        streams = [[] for _ in range(7)]
        for seed in range(786004+12*b,786012+12*b):
            w,order = scene(seed)
            x = order[0]
            for t,g,_,_,first in choose(source(w,order),fit,False):
                if (t,g) not in TEST:
                    continue
                a = first[0]
                y = w[x^(1<<a)]
                delta = (w[x][t]^y[t],w[x][g]^y[g])
                h = 2*delta[0]+delta[1]
                records.append([a,h])
                if h!=2:
                    bits = [delta[r] for _,r in fits]+[delta[0],delta[1],int(h==1),delta[role]]
                    for stream,v in zip(streams,bits,strict=True):
                        stream.append(v)
        check(len(records)==192)
        blocks.append(dict(fits=fits,unique=unique,drift=drift,records=records,
                           streams=["".join(map(str,s)) for s in streams]))
    return blocks


def main(mode):
    from run78 import local,parent,Register
    old,tag = local(parent.fetch)("transfer84")
    check(tag=="ad54a712c102e32892b63562017a402646430867f56dbc7ba8a76837a077a612")
    data = acquire()
    bank = Register()
    bank.store = old["register"]["stream"]
    alphabet = old["alphabet"]
    values = bank.get(alphabet)
    check(sorted(values)==list(range(16)))
    raw = json.dumps(data,sort_keys=True,separators=(",",":")).encode()
    indices = "".join(format(values.index(int(d,16)),"x") for d in raw.hex())
    bank.check_parent()
    local(parent.seal)("memory85",dict(parent=tag,register=old["register"],
                       alphabet=alphabet,indices=indices),mode)
    saved,_ = local(parent.fetch)("memory85")
    restored = Register()
    restored.store = saved["register"]["stream"]
    vals = restored.get(saved["alphabet"])
    blob = bytes.fromhex("".join(format(vals[int(i,16)],"x") for i in saved["indices"]))
    restored.check_parent()
    check(blob==raw)
    save(mode,"source85.json",json.loads(blob))
    print("memory",len(raw),dict(bank.cost),dict(restored.cost))


if __name__=="__main__":
    main(sys.argv[1])
