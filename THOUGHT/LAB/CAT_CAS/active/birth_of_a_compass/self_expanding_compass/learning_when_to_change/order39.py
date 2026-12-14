"""Exploratory control after the primary score. Permute an identical workload.

FRAME: calibration
CONSTRUCTION INPUTS: frozen controller and a single actual halt site per job
VERIFICATION INPUTS: paired random, alternating and persistent orderings of the same tasks
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from random import Random
import sys
from operator39 import ACTIONS, require
from grade39 import cold, MODEL, total, score
from sessions39 import measure, session
from reader39 import ident, sources, seal


def orders(seed):
    rng = Random(seed)
    a,b = (0,16) if rng.getrandbits(1) else (16,0)
    for k in (1,2,4,8,16):
        yield str(k),[offset+i+j for i in range(0,16,k) for offset in (a,b) for j in range(k)]
    ids = list(range(32))
    rng.shuffle(ids)
    yield "shuffled",ids


def order(mode,recovered):
    (_,code),(rule,_,plan),exp = recovered
    results = []
    for i in range(64):
        seed = 3970000+10*i
        jobs = list(session("front",seed,16,7,11))+list(session("back",seed+1,16,7,11))
        book,_,_ = measure(jobs,code,rule,range(len(ACTIONS)))
        scores = {}
        for key,ids in orders(seed+2):
            require(sorted(ids)==list(range(32)),"bag")
            scores[key] = score([book[i] for i in ids],plan,exp)
            require(scores[key]["fixed"]==scores["1"]["fixed"] and
                    scores[key]["oracle"]==scores["1"]["oracle"],"order changed individual work")
        results.append(dict(seed=seed,bag=ident(book),scores=scores))
    summary = {k:total([r["scores"][k] for r in results]) for k in results[0]["scores"]}
    for k,t in summary.items():
        print("order",k,t["baseline"],t["learned"],t["cross"],t["gain_ppm"],
              t["wins"],t["losses"],flush=True)
    return seal("order39.holo",mode,dict(reader=MODEL,inputs=sources("order39.py","grade39.py"),
                                  records=results,summary=summary))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    order(sys.argv[1],cold())
