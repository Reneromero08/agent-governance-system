"""Recover the family of candidate extensions using public calibration alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use predicted replies to distinguish indistinguishable continuations and anonymous ports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from functools import lru_cache
from pathlib import Path
from random import Random
import sys

from plan_replies import check
ROOT = Path(__file__).resolve().parent
OLDER = ROOT.parent/"learning_the_comparison"
sys.path.insert(0,str(OLDER))
from comparison_memory import reopen as predecessor
from instruments import Instrument,diagnose,digest,ident,programs,select,start
from new_panels import Device,ALL,TAPS,space,code
from reader_bank import words_for

PARENT = "45e708cc8dcd8daeec81b74ef697b1cd9041d3bf998fdc4a44cd7af4aa040fc3"


@lru_cache(None)
def previous():
    return predecessor(PARENT)


def coordinates(w):
    instance = Instrument(w,10)
    family,terms = previous()[1]["active"]
    desc = [instance.describe(j) for j in range(len(programs()))]
    j,votes = select(family,terms,desc)
    rejected = instance.launch(j)
    classes = {0:[0]}
    for mask,cut,flags in instance.reader.table:
        if flags&64:
            classes.setdefault(cut,[]).append(mask)
    check(len(classes)==4,"No two-coordinate source")
    silent = classes.pop(0)
    basis = []
    for m in sorted(silent):
        if m not in space(basis):
            basis.append(m)
    kernel = space(basis)
    check(sorted(kernel)==sorted(silent) and basis,"No hidden direction")
    ordered = sorted((sorted(v) for v in classes.values()))
    check(all(sorted(v[0]^x for x in kernel)==v for v in ordered),"Invalid translation orbit")
    x,y = [v[0] for v in ordered[:2]]
    check(x^y in ordered[2],"Inconsistent public classes")
    check(rejected.get("reason")=="ambiguous","Previous procedure did not signal ambiguity")
    return dict(kernel=kernel,x=x,y=y,rank=len(basis),votes=votes,selected=j,
                veto=rejected,source=ident(vars(w)),table=ident(instance.reader.table))


def plane(x,y):
    return tuple(sorted((x,y,x^y)))


def extension(spec,world):
    k = spec["kernel"]
    b,a = divmod(world,len(k))
    return plane(spec["x"]^k[a],spec["y"]^k[b])


def basis_for(spec,action):
    d,a,b,_ = action
    k = spec["kernel"]
    return [spec["x"]^k[a],spec["y"]^k[b],k[d]]


def seeds(r):
    return [902000000+10000*r+i for i in range(4)]


def layout(seed,r):
    rng = Random(seed)
    while True:
        masks = rng.sample(range(1,1024),r+2)
        if min(x.bit_count() for x in space(masks)[1:])>=2:
            break
    bins = [[] for _ in range(1<<(r+2))]
    for word in range(1024):
        bins[code(masks,word)].append(word)
    for items in bins:
        rng.shuffle(items)
    if 0 in bins[0][-2:]:
        j = bins[0].index(0)
        bins[0][0],bins[0][j] = bins[0][j],bins[0][0]
    taps = rng.choices(TAPS,k=10)
    names = rng.sample(range(4),4)
    return masks,bins,taps,names


def device(rows,taps):
    decks = tuple(tuple(t if x>>i&1 else ALL^t for x,y in rows) for i,t in enumerate(taps))
    return Device(decks,(1,)*len(taps),tuple((0,y) for x,y in rows),2)


def public(seed,r):
    _,bins,taps,names = layout(seed,r)
    rows = [(v,names[i]) for i in range(4) for v in bins[i][:-2]]
    Random(seed+33198).shuffle(rows)
    return device(rows,taps)
