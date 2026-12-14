"""Falsify smaller refits using only requests from the saved replay panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh panel_memory242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure prior information for reliable 94-sample navigation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations

from bound235 import load,pins
from check_memory242 import local_price
from compass_reliable import Planner,links,regions
from lazy242 import tags
from memory242 import proposals
from partial242 import Archive,WIDTH
from peel227 import need,digest,encoded,mode,save
from prior_codec242 import acquire,fit


def search(a,boxes,sector,cap,fee,blocked):
    """The full possible components are independent under every refit."""
    veto = sorted(p for p in blocked if p[0] in sector)
    base = set().union(*veto)
    extra = sorted(sector-base)
    # A fixed pair permitting 94 must be honored. One such failing request
    # suffices. Keep the index of a real global request for each projection.
    panel = {}
    for index,(_,q) in enumerate(proposals(a.n)):
        if tuple(sorted(q[:2])) not in blocked:
            start = tuple(i for i in q[:2] if i in sector)
            tail = tuple(i for i in q[2:] if i in sector)
            panel.setdefault((start,tail),(index,q))
    trials = sorted(panel.values(),key=lambda z: -len(sector.intersection(z[1][:2])))

    @lru_cache(None)
    def price(order):
        return local_price(a,order)

    def witness(mask):
        rules = fit(a.n,{i:boxes[i] for i in mask})
        for i,j in veto:
            # Rejection factors over disjoint groups. A rejection with
            # separated endpoints would also veto a feasible singleton
            # paired with an outside ID, which violates the same test.
            if not any(i in r[0] and j in r[0] for r in rules):
                return "missing_joint_rule",i,j
        planner = Planner(rules)
        # Defer costly branches in the witness search. An unfinished
        # search never counts as evidence against a mask.
        class Defer(Exception):
            pass
        check = planner.allowed
        def limited(c,subset):
            if check.cache_info().misses>bound:
                raise Defer
            return check(c,subset)
        planner.allowed = limited
        retry = []
        for t,(idx,q) in enumerate(trials):
            bound = check.cache_info().misses+125
            try:
                order,failed = planner.arrange(q)
            except Defer:
                retry.append((idx,q))
                continue
            if failed:
                result = ("rejected_safe",idx)
            else:
                cost = price(tuple(i for i in order if i in sector))
                need(cost>=fee,"Local lower bound violated")
                if cost==fee:
                    continue
                result = ("extra_readings",idx,cost-fee)
            # Prioritize this counterexample on the next nearby mask.
            trials.insert(0,trials.pop(t))
            return result
        planner.allowed = check
        for idx,q in retry:
            order,failed = planner.arrange(q)
            if failed:
                return "rejected_safe",idx
            cost = price(tuple(i for i in order if i in sector))
            if cost>fee:
                return "extra_readings",idx,cost-fee
        for i,j in veto:
            _,failed = planner.arrange([i,j]+[k for k in range(a.n) if k not in (i,j)])
            if not failed:
                return "accepted_blocked",i,j
        raise ValueError("Unresolved mask "+str(sorted(mask)))

    log = []
    for k in range(cap-len(base)):
        for rest in combinations(extra,k):
            mask = base|set(rest)
            log.append((sorted(mask),witness(mask)))
    stats = Counter(t[0] for _,t in log)
    print(len(sector),len(log),stats,flush=True)
    return dict(sector=sorted(sector),minimum=cap,fee=fee,required=sorted(base),
                checked=len(log),reasons=stats,projections=len(panel),seal=digest(encoded(log)))


def run(write):
    ref = load("memory242.json")
    mask = set(ref["mask"])
    veto = set(map(tuple,ref["blocked"]))
    final = load("gap_witness242.json")["final"]
    with Archive() as a:
        boxes = acquire(a.n,a.read,range(a.n))
        solid,uncertain = links([boxes[i] for i in range(a.n)],tags(a.n),WIDTH)
        sectors = regions(a.n,solid+uncertain)
        need(all(any(set(p)<=s for s in sectors) for p in veto),"Spanning veto")
        need(all(any(set(p["ids"])<=s for s in sectors) for p in final),"Spanning fee")
        out = []
        for sector in sectors:
            cap = len(sector & mask)
            if cap:
                fee = sum(p["need"]-2 for p in final if set(p["ids"])<=sector)
                out.append(search(a,boxes,sector,cap,fee,veto))
    need(sum(r["minimum"] for r in out)==ref["minimum"],"Lost a block")
    result = dict(inputs=pins("panel_memory242.py","memory242.json","gap_witness242.json"),
                  parts=out,checked=sum(r["checked"] for r in out))
    save("panel_memory242.json",encoded(result),write)


if __name__=="__main__":
    run(mode())
