"""Plan a retry only from the public game and the first search's own trace.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, paired modular readings, public triples and anonymous planner scores
VERIFICATION INPUTS: fresh fixed references, every physical fault, matched training, search costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run67.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate feasible failures and learn to search the same space better
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter
from random import Random
import numpy as np
from source67 import require,digest
from rank67 import openings,overhead,POLICIES
from school67 import MAPS
from exchange67 import transport
from search67 import Job

# Count every executed run once, including rejected work and validation.
def charge(totals,record):
    z = record["work"]
    totals.update(solves=1)
    totals.update({k:x for k,x in z.items() if k not in ("cap","ref","root")})
    totals.update({"verified_"+k:v for k,v in record["events"].items() if k!="max_depth"})


def take(totals,job,a,order=()):
    row,T = job.solve(a,order)
    charge(totals,row)
    return row,T


def move(totals,job,a,T,p,original):
    b,out = transport(job,a,T,p,original)
    totals.update(exchanged=1,relabelled=2*out["nodes"])
    totals.update({"transport_"+k:v for k,v in out["events"].items() if k!="max_depth"})
    return b,out


def blind_retry(job,a,failed,totals,arms=None):
    orders,stats = openings(job,a,failed)
    totals.update({k:v for k,v in stats.items() if isinstance(v,int)})
    training = arms is None
    if training:
        arms = {str(i):i for i in range(len(POLICIES))}
    else:
        # Destroy feature association without changing coefficient, pool or cost.
        indices = list(range(len(stats["pool"])))
        Random(int(digest([job.raw.tolist(),a,9127]),16)).shuffle(indices)
        p = POLICIES[arms["mirror"]]
        rows = stats["positions"]
        def key(i):
            return sum(x*y for x,y in zip(p,rows[indices[i]],strict=True))
        orders["shuffled"] = tuple(stats["pool"][i] for i in sorted(range(len(rows)),key=key)[:3])
    evidence,cache = [],{}
    by_arm = {}
    winner = None
    for name,h in arms.items():
        seq = orders[h]
        if seq and seq not in cache:
            data,T = take(totals,job,a,seq)
            cache[seq] = len(evidence),T
            evidence.append(dict(seq=seq,**data))
        if seq:
            i,T = cache[seq]
            z = evidence[i]["work"]
            if name=="mirror" and z["ok"]:
                winner = T
        else:
            i = -1
            z = Counter()
        prep = overhead(stats,arms["mirror"] if h=="shuffled" else h)
        by_arm[name] = dict(index=i,score=[z["ok"],z["visits"],z["labels"]+prep],prep=prep)
    require(all(v["score"][1]<=job.budget for v in by_arm.values()),"retry budget")
    return dict(prices=stats,arms=by_arm,attempts=evidence),winner


def validation(learned):
    fit = learned["arms"]
    arms = dict(mirror=fit["mirror"]["arm"],ordinary=fit["ordinary"]["arm"],
                no_reverse=fit["mirror"]["no_reverse"],no_children=fit["mirror"]["no_children"],
                forward=0,reciprocal=1,spread=2,peak=3,scarcity=4,balanced=5)
    for s in ("wide","base","backward","shuffled","random0","random1","random2","random3"):
        arms[s] = s
    return arms


def evaluate(job,a,first,totals,learned,p):
    require(not first["work"]["ok"],"solved target")
    result,T = blind_retry(job,a,first,totals,validation(learned))
    if T is not None and T[1,0]<job.n:
        i = result["arms"]["mirror"]["index"]
        b,swap = move(totals,job,a,T,p,result["attempts"][i]["events"])
        second,_ = take(totals,job,b)
        result["child"] = dict(ref=b,swap=swap,parent=second)
    return result
