"""Choose placements from live hypotheses without seeing a true origin or a calibration counter.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reduce the cost of service from the prices of earlier jobs while carrying the live family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees with passive observation of the price of each requested service
"""
from pathlib import Path
from random import Random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent/"extending_the_probe"
sys.path.insert(0,str(PREV))
from bind_extension import model,prices,prior
from edit_memory import check,ident,reopen

PARENT = "3df184eb3b758e958b06164a95e6788f6e7aeb9d68e7697a410b7cacc4ade9f1"


def requests(seed,r):
    rng = Random(seed)
    for mode in ("and","cubic","table"):
        for _ in range(4):
            if mode=="table":
                f = rng.getrandbits(4**r)
            else:
                used = {0}
                masks = []
                while len(masks)<4:
                    m = rng.randrange(1,4**r)
                    if m not in used:
                        used |= {x^m for x in used}
                        masks.append(m)
                flips = [rng.randrange(2) for _ in masks]
                f = 0
                for w in range(4**r):
                    a,b,c,d = [((m&w).bit_count()+v)&1 for m,v in zip(masks,flips,strict=True)]
                    f |= ((a&b) if mode=="and" else ((a&b&c)^d))<<w
            yield mode,f


def stream(seed,r,affine=False):
    if affine:
        rng = Random(seed)
        masks = rng.sample(range(1,4**r),12)
        return [("affine",sum(((j&m).bit_count()%2)<<j for j in range(4**r))) for m in masks]
    jobs = list(requests(seed,r))
    Random(seed+20000).shuffle(jobs)
    return jobs


def matrix(values):
    col = np.arange(len(values))
    return np.array(values,dtype=np.int64)[col[:,None]^col[None,:]]


def differences(now,anchor):
    if anchor is None:
        # Without a reference, any origin fits the first reading.
        return np.zeros_like(now)
    return now-anchor


def split(xs):
    return [np.flatnonzero(xs==v) for v in np.unique(xs)]


def preview_cost(live,now,reply,future):
    # Exact expectation up to division by the uniform support size.
    # For each first action consider every possible bill group and
    # independently minimize the next price over all placements.
    totals = now.sum(axis=1)
    for k,signals in enumerate(reply):
        for cell in split(signals):
            totals[k] += future[:,live[cell]].sum(axis=1).min()
    return totals


def propose(mode,live,table,anchor,future=None):
    current = table[:,live]
    signals = differences(current,None if anchor is None else anchor[live])
    sums = current.sum(axis=1)
    if mode=="stay":
        choice = 0
    elif mode=="preview" and future is not None:
        choice = int(preview_cost(live,current,signals,future).argmin())
    elif mode=="ties":
        def key(k):
            _,hist = np.unique(signals[k],return_counts=True)
            return int(hist@hist),int(k)
        choice = int(min(np.flatnonzero(sums==sums.min()),key=key))
    else:
        check(mode in ("greedy","known","preview"),"Unknown strategy")
        choice = int(sums.argmin())
    certificate = bool(np.all(current[choice]==table.min()))
    return choice,signals[choice],certificate


def triple(tables):
    # The first observed difference is zero. With all origins
    # equally likely any fixed first shift is a permutation of
    # the hidden origin, so shift zero is without loss.
    p,q,r = tables[:3]
    totals = preview_cost(np.arange(len(p)),q,q-p[0],r)
    return int(p[0].sum()+totals.min()-len(p)*(p.min()+q.min()+r.min())),int(totals.argmin())


def predict(agent,jobs):
    return [matrix(prices(agent,f,prior()[1][1])) for _,f in jobs]
