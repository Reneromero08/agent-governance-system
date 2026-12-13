"""Seal a single probe for each arm before either planner sees any new offer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a lost distinction in earlier trials and learn how to expose it on new menus
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from fractions import Fraction
from itertools import combinations
from random import Random

from learn_order import Scores,check,ident,start
from order_weights import PICKS,cli,reopen,save,seal
from prior_menus import compose,draw,features,initial,inspect,installation

ARMS = ("learned","inherited","random","averaged","simple")
# (0,1,-1) in the lexicographic signed ternary basis.
SIMPLE = 2*(27*15+15)


def tests():
    for level in range(4):
        for j in range(64):
            seed = 841000000+10000*level+j
            w = (installation(seed,4<<level,"mixed",3) if level<3 else draw(2,seed))
            yield level,seed,w


def blocks(w,seed):
    rng = Random(seed+700000)
    pairs = list(combinations(range(len(w.decks)),2))
    rng.shuffle(pairs)
    for i,j in pairs:
        product = compose(w,i,j)
        if product is not None:
            n = len(product.decks)
            first = rng.randrange(n)
            yield i,j,product,[(first+k)%n for k in range(n)]


def propose_trial(w,seed,active):
    (rank,live,expand),state,_,_ = start()
    check(not live and expand and not state[0],"Different ranking")
    view = (0,initial()[0])
    jobs = []
    work = dict(products=0,rotations=0,single=0,double=0)
    for i,j,z,shifts in blocks(w,seed):
        obs = inspect(z)
        yes = (obs.extra & state[1]).bit_count()
        division = min(yes,state[1].bit_count()-yes)
        x = features(obs,view)
        old = tuple(s*x[k] for k,s in rank)
        model = Scores(z)
        work["products"] += 1
        work["rotations"] += model.n
        work["single"] += model.n
        work["double"] += model.n*(model.n-1)//2
        scores = [model.predictions(r) for r in shifts]
        learned = [int(v[active].sum()) for v in scores]
        average = Fraction(sum(learned),len(shifts))
        for r,v,count in zip(shifts,scores,learned,strict=True):
            jobs.append(dict(action=[i,j,r],split=division,old=old,learned=count,
                             averaged=[average.numerator,average.denominator],simple=int(v[SIMPLE])))
    check(jobs,"Empty pool")
    best = max(row["split"] for row in jobs)
    pool = [row for row in jobs if row["split"]==best]
    picks = {}
    for arm in ARMS:
        def key(row):
            score = (0 if arm=="inherited" else Fraction(*row[arm]) if arm=="averaged"
                     else row[arm])
            return score,row["old"]
        choice = Random(seed+900000).choice(pool) if arm=="random" else max(pool,key=key)
        picks[arm] = choice
    return dict(world=ident(vars(w)),picks=picks,bill=work,options=ident(jobs),
                disagreement=sum(bool(q["split"]) for q in jobs))


def bind(write,pin):
    _,active = reopen(pin)
    rows = []
    for level,seed,w in tests():
        record = propose_trial(w,seed,active)
        rows.append(dict(level=level,seed=seed,**record))
        if len(rows)%64==0:
            print("Bound",len(rows),flush=True)
    check(len({r["world"] for r in rows})==len(rows)==256,"Repeated source")
    save("picks.holo",seal(PICKS,dict(reader=pin,rows=rows)),write)


if __name__=="__main__":
    bind(*cli(1))
