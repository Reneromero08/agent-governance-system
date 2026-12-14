"""Forecast which of two inherited procedures will cost less from past replies.

FRAME: bridge
CONSTRUCTION INPUTS: a starting instruction, its actual halt site and a signed history
VERIFICATION INPUTS: paired cost traces and a separately executed sequential evaluator
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from pathlib import Path
from itertools import combinations_with_replacement
from math import prod
import sys

HERE = Path(__file__).resolve().parent
LAST = HERE.parent/"learning_when_to_change"
PEER = HERE.parents[1]/"neon_compass_aids"/"knowability_bridge"
sys.path.insert(1,str(LAST))
from operator39 import require, ACTIONS, solve, port

LIMIT = 10
TERMS = ([(i,) for i in range(LIMIT)]+[t for t in combinations_with_replacement(range(LIMIT),3)
                                     if t[0]!=t[-1]])
require(len(TERMS)==220 and ACTIONS[16:]==("both","both_front"),"language")


def relation(arm,site):
    # 0 = acceptance, 1 = stop near the reserved end, 2 = far end,
    # 3 = join and 4 = other. Mirror both the action and the end.
    if site in (1,2) and arm==16:
        return 3-site
    return site


def vote(symbols,arm,site):
    return (2*arm-33)*symbols[relation(arm,site)]


def width(terms):
    return 1+max((max(TERMS[k]) for k,_ in terms),default=0)


def encode(policy):
    symbols,threshold,terms = policy
    require(len(symbols)==5 and all(i in (-1,0,1) for i in symbols),"alphabet")
    tag = sum((v+1)*3**i for i,v in enumerate(symbols))
    return [tag,threshold]+[j for k,w in terms for j in (k,w+128)]


def decode(raw):
    require(len(raw)%2==0 and 2<=len(raw)<=26 and all(type(k)==int and 0<=k<256 for k in raw),
            "wrong length")
    symbols = tuple((raw[0]//(3**i))%3-1 for i in range(5))
    terms = tuple((k,w-128) for k,w in zip(raw[2::2],raw[3::2],strict=True))
    require(all(k<len(TERMS) and w for k,w in terms) and len(dict(terms))==len(terms),"terms")
    policy = symbols,raw[1],terms
    require(encode(policy)==raw,"noncanonical")
    return policy


def forecast(terms,history):
    return sum(w*prod(history[i] for i in TERMS[k]) for k,w in terms)


def decide(score,threshold):
    return int(score>threshold)-int(score < -threshold)


def compile_rule(policy):
    # Base-three state with most recent vote in the least significant trit.
    # Precompute updates for every padded history including erasures.
    import numpy as np
    symbols,threshold,terms = policy
    d = width(terms)
    states = np.arange(3**d,dtype=np.int32)
    digits = [(states//(3**i))%3-1 for i in range(d)]
    v = np.zeros_like(states)
    for k,w in terms:
        v += w*prod(digits[i] for i in TERMS[k])
    arr = (v>threshold).astype(np.int8)-(v < -threshold).astype(np.int8)
    require(np.array_equal(arr,-arr[::-1]),"broken reflection")
    return tuple(map(int,arr))


def update(table,policy,state,arm,site):
    x = vote(policy[0],arm,site)
    state = (3*state+x+1)%len(table)
    target = table[state]
    return state,(arm if not target else 16+int(target>0)),x,target


def play(book,policy,table,trace=False,reset=None):
    # The only observed reply entering update is the current halt site.
    # Keep the action on a tie or inside the dead zone.
    arm = 17
    state = len(table)//2
    total = switches = 0
    log = []
    for i,row in enumerate(book):
        if reset and i%reset==0:
            state = len(table)//2
        paid = row[2][arm]
        total += paid
        if i+1<len(book):
            site = row[3][arm]
            state,nxt,x,target = update(table,policy,state,arm,site)
            total += 1+int(nxt!=arm)
            switches += int(nxt!=arm)
            if trace:
                log.append([arm,paid,site,state,x,target,nxt])
            arm = nxt
        elif trace:
            log.append([arm,paid,row[3][arm],state,0,0,arm])
    return total,switches,log
