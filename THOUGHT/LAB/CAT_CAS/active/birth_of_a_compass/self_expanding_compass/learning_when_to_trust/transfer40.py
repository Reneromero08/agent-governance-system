"""Test fresh matched bags, new rhythms and the old Compass workload.

FRAME: calibration
CONSTRUCTION INPUTS: one immutable predictor, its own halt site and inherited two-way service
VERIFICATION INPUTS: other outcomes, held-out orderings, independent graph and group graders
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from collections import defaultdict
from random import Random
import sys
from trust40 import require, port, solve, ACTIONS
from grade40 import Judge, summary, cold, MODEL, seal, ident, sources, flipped
from practice40 import blocks, bag, paired
from sessions39 import session, measure
from order39 import orders
from operator39 import make, pool
from unseen import independent


def group(records):
    totals = {}
    for key,rs in records.items():
        s = totals[key] = summary(rs)
        print(key,*(s[k] for k in ("fixed","cross","neon","learned","linear","gain_ppm")),flush=True)
    return dict(summary=totals,records=dict(records))


def matched(judge):
    records = defaultdict(list)
    for i in range(64):
        seed = 4030000+10*i
        book,_,_ = measure(bag(seed),judge.code,judge.rule,range(len(ACTIONS)))
        base = None
        for key,ids in orders(seed+2):
            require(sorted(ids)==list(range(32)),"permutation")
            result,_,log = judge.compare([book[j] for j in ids])
            if base is None:
                base = result["fixed"]
            require(result["fixed"]==base,"fixed cost drift")
            records[key].append(dict(seed=seed,trace=ident(log),**result))
    return group(records)


def unseen(seed):
    rng = Random(seed+1)
    for k in (3,5,7):
        yield str(k),blocks(k,rng.getrandbits(1),84)
    for key,prob in (("persistent90",1),("alternate90",9),("independent",5)):
        seq = [rng.getrandbits(1)]
        for _ in range(83):
            seq.append(seq[-1]^int(rng.randrange(10)<prob))
        yield key,seq


def rhythms(judge):
    records = defaultdict(list)
    for i in range(48):
        seed = 4040000+10*i
        jobs = list(session("front",seed,84,7,11))
        orig = paired(jobs,judge.code,judge.rule)
        rev = paired([flipped(r,1) for r in jobs],judge.code,judge.rule)
        for key,sides in unseen(seed):
            book = [(orig,rev)[s][j] for j,s in enumerate(sides)]
            result,_,log = judge.compare(book)
            records[key].append(dict(seed=seed,trace=ident(log),**result))
    return group(records)


def panels(judge,reader):
    records = defaultdict(list)
    for k,name in enumerate(("shift5","graph","clock")):
        for i in range(750,782):
            p = make(name,i)
            rows = pool(p.offers,p.q,reader)
            rows.sort(key=lambda r:sum(map(bool,r)))
            book = []
            split = cached = parent = positive = 0
            for j,row in enumerate(rows):
                x,op = port(row,p.q,4060000+1000000*k+1000*(i-750)+j)
                methods = (0,1,14,16,17)
                outputs = [solve(judge.code,judge.rule,a,x,op) for a in methods]
                answer = independent(name,row) is not None
                require(all(t[0]==answer for t in outputs),"offer error")
                cost = [sum(t[1]) for t in outputs]
                cached += cost[0]
                parent += cost[1]
                split += cost[2]
                positive += int(answer)
                book.append((len(row),answer,(None,)*16+tuple(cost[-2:]),
                              (None,)*16+tuple(t[6] for t in outputs[-2:])))
            result,_,log = judge.compare(book)
            result["cost"].update(parent=parent,cached=cached,split=split,jobs=len(rows),positive=positive)
            records[name].append(dict(index=i,trace=ident(log),book=ident(book),**result))
    all_panels = summary(sum(records.values(),[]))
    print("offers",all_panels,flush=True)
    return dict(all_panels=all_panels,**group(records))


def transfer(mode,data):
    judge = Judge(data)
    return seal("transfer40.holo",mode,dict(reader=MODEL,inputs=sources("grade40.py","transfer40.py"),
                    matched=matched(judge),rhythms=rhythms(judge),panels=panels(judge,data[0][0])))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    transfer(sys.argv[1],cold())
