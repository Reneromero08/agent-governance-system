"""Deploy inferred models with only paid hit or miss feedback. Never import the environment.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
from base64 import b64encode,b64decode
from collections import deque
from random import Random
import zlib

from apparatus import check,START,TEST
from buy import initial
from induction import winner,rebuild,CALIBRATION


FORECAST = ("learner","greedy","open","static")
ACTIVE = (*FORECAST,"recent")
COMPARATORS = ("legacy","shuffled","online")


def compress(log):
    return b64encode(zlib.compress(bytes(log),6)).decode("ascii")


def unpack(data):
    return zlib.decompress(b64decode(data,validate=True))


class Recent:
    # Discounted empirical performance with regular exploration.
    def __init__(self,bits):
        self.rng = Random(607441)
        self.q = [1.]*6
        self.n = [2.]*6
        for i,b in zip(CALIBRATION,bits,strict=True):
            self.observe(i,b)

    def observe(self,i,b):
        for j in range(6):
            self.q[j] *= .985
            self.n[j] *= .985
        self.q[i] += b
        self.n[i] += 1

    def choose(self):
        if self.rng.random()<.06:
            return self.rng.randrange(6)
        return max(range(6),key=lambda j:(self.q[j]+1)/(self.n[j]+2))


def use(pay,spec):
    rule,legacy = spec
    state = initial(pay)
    options = state["models"]
    # The open comparison searches every available window without
    # imposing a learned family or complexity charge.
    indices = [winner(options,rule)]*2+[winner(options,[0,4,0]),0]
    forecasts = [rebuild(options[i]) for i in indices]
    recent = Recent(bytes.fromhex(state["cal"]))

    rng = Random(922445)
    simple = legacy
    for _ in range(START):
        hit = pay([legacy,64,simple])[2]
        if not hit:
            simple = (simple+rng.randrange(1,65))%65

    # The comparator actions have no access to another arm's responses.
    estimates = bytearray()
    changed = 0
    for _ in range(TEST):
        acts = []
        for j,f in enumerate(forecasts):
            index,value = f.act(two=j in (0,2))
            if j==0:
                changed += int(index!=f.act(two=False)[0])
            estimates.append(round(value*255))
            acts.append(index)
        acts.append(recent.choose())
        selected = [state["orders"][j] for j in acts]
        bits = pay([*selected,legacy,64,simple])
        for j,f in enumerate(forecasts):
            f.update(acts[j],bits[j])
        recent.observe(acts[-1],bits[4])
        if not bits[-1]:
            simple = (simple+rng.randrange(1,65))%65
    state.update(indices=indices,predictions=compress(estimates),
                 posterior=[f.p.tolist() for f in forecasts],non_greedy=changed)
    return state
