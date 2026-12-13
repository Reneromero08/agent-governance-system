"""Compute public votes and retain every coherent decision rule after each trial.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use the surviving family to learn which challenge improves a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software phase decks with two inherited planners and public calibration data
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import numpy as np

from trial_worlds import BASE,PREV,ALL
from challenge import (STRATEGY,PIN,Builder,COLUMNS,WORDS,check,digest,family,ident,
                       lineage,load,menu,propose,rewire,sample,select)
from plan_inquiry import Menu,measures
from panels_inquiry import ODD

ANCHOR = "2e57e7dd74fb5de924d0b0f7c519d523384d3e983489505621c8a7919f990c77"
STAGES = ("unsplit","single","pair")
COEFF = np.array(list(product((-1,0,1),repeat=3)),dtype=np.int64)
LEFT,RIGHT = np.triu_indices(81,1)
WIDTH = 6*len(LEFT)
TAPS = {v:i for i,v in enumerate(ODD) if i}
WEIGHTS = np.asarray(WORDS)
FEATURES = COLUMNS+tuple(f"{width}_{ext}_{letter}" for width in STAGES[1:]
                         for ext in ("min","max") for letter in "ABC")


def bits(v):
    return int.from_bytes(np.packbits(v,bitorder="little").tobytes(),"little")


def codes(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length()-1
        mask -= low


def fastmenu(w):
    """An address is a single nonconstant character, up to complementation."""
    qs = []
    for j,col in enumerate(w.decks):
        x = col[0]
        m = TAPS.get(x,TAPS.get(x^ALL))
        check(m and set(col)=={x,x^ALL} and w.prices[j]==1,"Unsupported address")
        qs.append((j,m,1,tuple(-128 if v==ODD[m] else 128 for v in col)))
    return Menu(w.roles,tuple(qs),w.budget)


def syntax(i):
    k,r = divmod(i,6)
    def term(index):
        stage,w = divmod(int(index),27)
        return STAGES[stage],COEFF[w].tolist()
    return term(LEFT[k]),("<","=",">")[r//2],term(RIGHT[k]),r%2


def compare(scalars,subset=None):
    if subset is None:
        p,q = scalars[LEFT],scalars[RIGHT]
        tests = np.stack((p<q,p==q,p>q),axis=1)
        return bits(np.stack((tests,~tests),axis=2).ravel())
    pos,flip = np.divmod(subset,6)
    p,q = scalars[LEFT[pos]],scalars[RIGHT[pos]]
    return bits(((p>q).astype(int)-(p<q).astype(int)+1==flip//2)^(flip%2==1))


@dataclass(frozen=True)
class Observation:
    fixed: tuple
    old: int
    extra: int


def observe(d,guard,rivals,patterns,subset=None):
    """Only counts on the public menu. No tree, task name or oracle."""
    b = Builder(d,patterns)
    n = len(d.questions)
    check(len(b.allowed)==n and all(q[2]==1 for q in d.questions),"Unexpected prices")
    opts = b.options(b.live,2,2)
    raw = [np.array([s for a,s,p in opts if len(a)==k]) for k in (1,2)]
    before = measures(d.roles,b.live)
    x,y = [(cuts@COEFF.T).max(axis=0) for cuts in raw]
    scalars = np.concatenate((COEFF@np.asarray(before),x,y))
    factor = 1 << (2-WEIGHTS[:,3])
    single = np.repeat(x,4)*4
    joint = np.repeat(y,4)*factor
    ix,m,rev = rivals.T
    votes = (16*joint[ix]>m*single[ix])^rev
    j,k,r = guard
    gap = int(16*joint[j]-k*single[j])
    parts = [tuple(v==q[3][0] for v in q[3]) for q in d.questions]
    counts = Counter(parts)
    fixed = (n,len(set(q[0] for q in d.questions)),len(counts),max(counts.values()),
             int(gap>0)^r,abs(gap))
    extremes = tuple(int(v) for cuts in raw for f in (np.min,np.max) for v in f(cuts,axis=0))
    return Observation(fixed+extremes,bits(votes),compare(scalars,subset))


def filter_votes(mask,votes,won):
    if won[0]==won[1]:
        return mask
    return mask & (votes if won[1] else ~votes)


@lru_cache(None)
def archive():
    packet = load("strategy.holo",STRATEGY,ANCHOR)
    parent,guard,procedures,patterns = lineage()
    rivals = family()
    check(digest(packet["parent"].encode())==PIN and packet["family"]==rivals.tolist(),
          "History disconnected")
    chosen = old = (1<<len(rivals))-1
    extra = (1<<WIDTH)-1
    for d,won in zip(sample(752000000,12),parent["search"]["outcomes"],strict=True):
        ob = observe(d,guard,rivals,patterns)
        check(filter_votes(old,ob.old,won)==old,"Original rule mismatch")
        extra = filter_votes(extra,ob.extra,won)
    trace = []
    repeated = False
    for i,row in enumerate(packet["records"]):
        worlds,actions = propose(row["seed"],((2,0),(4,3))[i%2])
        check(ident(actions)==ident(row["actions"]),"Rewiring drift")
        at = select(row["features"],packet["ranking"])
        for j,(a,trial) in enumerate(zip(actions,row["outcomes"],strict=True)):
            w = rewire(worlds,a)
            check(ident(vars(w))==trial["world"],"Wrong old trial")
            ob = observe(fastmenu(w),guard,rivals,patterns)
            won = trial["won"]
            old = filter_votes(old,ob.old,won)
            extra = filter_votes(extra,ob.extra,won)
            if j==at:
                before = chosen
                chosen = filter_votes(chosen,ob.old,won)
                miss = bool(not won[ob.fixed[4]] and won[1-ob.fixed[4]])
                repeated |= miss and chosen==before
        trace.append([at,chosen.bit_count(),old.bit_count(),extra.bit_count()])
    check(old and extra and not (old & ~chosen),"Inconsistent training archive")
    return dict(first=old,second=list(codes(extra)),ranking=packet["ranking"],
                trace=trace,trigger=bool(repeated and chosen!=old),selected=chosen)


@lru_cache(None)
def compiled():
    return (lineage()[1],family(),lineage()[3],np.asarray(archive()["second"],dtype=int))


def inspect(w):
    return observe(fastmenu(w),*compiled())


def initial():
    data = archive()
    return data["first"],(1<<len(data["second"]))-1


def update(state,ob,won):
    # The cached second intersection is observationally identical to
    # replaying all receipts if a strategy requests an expansion.
    return tuple(filter_votes(mask,column,won)
                 for mask,column in zip(state,(ob.old,ob.extra),strict=True))


def current(state,expand):
    return (0,state[0]) if state[0] or not expand else (1,state[1])


def release(ob,state,expand):
    branch,mask = current(state,expand)
    yes = (ob.old,ob.extra)[branch]&mask
    return -1 if not mask or (yes and yes!=mask) else int(bool(yes))


def features(ob,view):
    branch,mask = view
    yes = (mask&(ob.old,ob.extra)[branch]).bit_count()
    no = mask.bit_count()-yes
    return ob.fixed[:6]+(no,yes,yes if not ob.fixed[4] else no,min(no,yes))+ob.fixed[6:]


@lru_cache(None)
def programs():
    order = list(product(range(len(FEATURES)),(1,-1)))
    ranks = [(a,) for a in order]+[(a,b) for a in order for b in order if a[0]!=b[0]]
    return tuple((rank,live,expand) for rank in ranks for live,expand in product((0,1),repeat=2))


def pick(pool,state,program,mode="learned"):
    rank,live,expand = program
    if mode=="first":
        return 0
    if mode=="inherited":
        view = (0,(1<<len(family()))-1)
        rank = archive()["ranking"]
    else:
        view = current(state if live else initial(),expand)
    return select([features(ob,view) for ob in pool],rank)
