"""Offer measurements separately from sensor identity, support and noise schedule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_law_growth.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, expand a sensor language from unexplained readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite commutative machines, known binary query and error interfaces
"""
from random import Random
from itertools import product
from sys import path
from evidence import ROOT,check,digest
from meter import meter

OWNER = ROOT.parents[1]/'neon_compass_aids'/'blind_bridge_suite_v5'
PIN = '1d3c5cf439f15dbf2db9a3927d23029827d230af867b48ba105e9832734bf4d9'


def load():
    src = OWNER/'eigen_buddy_slack_aware_followup.py'
    check(digest(src.read_bytes())==PIN,'Different challenge owner')
    path.insert(0,str(OWNER))
    import eigen_buddy_slack_aware_followup as owner
    check(str(src)==owner.__file__,'Wrong domain')
    return owner


def bit(owner,d,s,q):
    machine = owner.nonmonotone_bit if d>=2 else owner.monotone_bit
    return machine(s,q,d%2)


def device(owner,n,s,d,flips,seed,cap):
    masks = []
    def evaluate(i,j):
        check(i==len(masks)-1 and not j,'Bad input')
        return bit(owner,d,s,masks[i])^int(i in flips)
    send,done = meter(cap,seed,cap,evaluate)
    def query(q):
        check(q not in masks and 0<q<(1<<n)-1,'Repeated or unavailable mask')
        masks.append(q)
        return send(len(masks)-1,0)
    return query,done


def calibration():
    owner = load()
    rng = Random(14062741)
    settings = list(product(range(4),range(1,7),range(3),range(2)))
    rng.shuffle(settings)
    for i,(d,size,k,_) in enumerate(settings):
        s = sum(1<<b for b in rng.sample(range(6),size))
        order = rng.sample(range(1,63),62)
        flips = rng.sample(range(62),k)
        query,bill = device(owner,6,s,d,flips,15396800+i,62)
        log = [(q,query(q)) for q in order]
        yield log,bill()
