"""Bound the calibration mask and certify all suffixes by local projections.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh memory242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure prior information for reliable 94-sample navigation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from itertools import combinations,permutations

from arrival242 import fixed
from check_reliable242 import prove
from compass_lazy import borrow
from compass_reliable import Closest,links,regions,run_live
from learn_prior242 import protect,vetoes,viable
from partial242 import Meter, WIDTH
from lazy242 import tags
from peel227 import need
from prior_codec242 import fit
from stream242 import Online


def lower(a,rows,proof,boxes,blocked,third):
    """Restricted to first-site masks with the original in-place planner."""
    n = a.n
    original = fit(n,boxes)
    prior = prove(rows,proof,original)
    need(prior["final"]==94 and blocked=={p for r in prior["fixed"] for p in r["stuck"]},
         "Wrong veto graph")
    paid = set().union(*(set(t["ids"]) for t in proof["final"]))
    ends = set().union(*blocked)
    need(ends.isdisjoint(third),"Double charge")
    def costs_extra(prefix):
        # Exact veto behavior keeps the first two. All other IDs are
        # appended here only to run the live reader on a complete order.
        need(tuple(sorted(prefix[:2])) not in blocked,"Already vetoed")
        order = list(prefix)+[i for i in range(n) if i not in prefix]
        log = run_live(n,a.read,fixed(order),True)
        need(any(j not in paid and k>1 for _,_,calls in log[:len(prefix)] for j,k in calls),
             "No wasted refinement")
    for i,pair in third.items():
        costs_extra((*pair,i))
    mandatory = ends|set(third)
    solid,open_edges = links([boxes[i] for i in range(n)],tags(n),WIDTH)
    sectors = regions(n,solid+open_edges)
    # Fitting a subset only deletes triples. No new possible component can
    # span two of these sectors. Reject every cheaper local mask.
    failures = []
    for sector in sectors:
        base = mandatory & sector
        if not base:
            continue
        expected = {p for p in blocked if p[0] in sector}
        probes = {7:[6,15,31,50,3,49,62],8:[9,37,44,46,58,67,56,33]}
        for extra in range(3):
            found = False
            for chosen in combinations(sorted(sector-base),extra):
                trial = base|set(chosen)
                rules = fit(n,{i:boxes[i] for i in trial})
                if vetoes(rules)!=expected:
                    failures.append([sorted(trial),"veto"])
                    continue
                if len(sector) in probes:
                    from compass_reliable import Planner
                    head = probes[len(sector)]
                    requested = head+[i for i in range(n) if i not in head]
                    prefix,failed = Planner(rules).arrange(requested)
                    need(not failed and set(prefix[:len(head)])==sector,"Local projection")
                    if extra==0 or (len(sector)==8 and 33 not in trial):
                        costs_extra(prefix[:len(head)])
                        failures.append([sorted(trial),prefix[:len(head)]])
                        continue
                found = True
                break
            if found:
                break
        need(found,"Missing local bound")
        yield dict(sector=sorted(sector),base=sorted(base),additional=extra,
                   rejected=failures)
        failures = []


def local_price(a,order):
    """Replay just one independent region. Keep real IDs and original roles."""
    with borrow(tags(a.n)) as column:
        meter = Meter(a.read)
        w = Online(column,WIDTH,meter.probe)
        w.reader = Closest(column,WIDTH,meter.probe,w.directory)
        for i in order:
            w.add(i)
        need(all(i in order for i,k in meter.calls),"Read across regions")
        return len(meter.calls)-len(order)


def upper(a,boxes,reduced):
    """A sufficient cost certificate for all permutations admitted by the plan."""
    original = fit(a.n,boxes)
    solid,open_edges = links([boxes[i] for i in range(a.n)],tags(a.n),WIDTH)
    sectors = regions(a.n,solid+open_edges)
    guards = []
    for rule in original:
        ids,_,hidden,_ = rule
        if not hidden:
            continue
        local = [r for r in reduced if set(r[0]).intersection(ids)]
        need(all(set(r[0])<=set(ids) for r in local),"Mixed projection")
        checks = protect(rule,local)
        need(checks>0,"Unprotected internal edge")
        guards.append([len(ids),checks])
    # Remove internal disputes that are joined by sure paths at every
    # admitted prefix. The two sure components of size 13 and 10 interact
    # only through one residual triple. Its price is checked separately.
    internal = {tuple(t) for _,_,hidden,_ in original for t in hidden}
    residual = set(open_edges)-internal
    out = []
    for sector in sectors:
        uncertain = {t for t in residual if t[0] in sector}
        if not uncertain:
            continue
        test = sector
        if len(sector)>8:
            need(len(uncertain)==1,"Several interacting bridges")
            edge = next(iter(uncertain))
            need(sum(bool(set(ids).intersection(edge)) for ids,_,_,_ in original)==2,
                 "Bridge does not cross")
            test = frozenset(edge)
        families = [(set(r[0]),viable(r)) for r in reduced if set(r[0])<=test]
        costs = set()
        count = 0
        for order in permutations(sorted(test)):
            if any((frozenset(order[:i])&g) not in L for i in range(2,len(test))
                   for g,L in families):
                continue
            costs.add(local_price(a,order))
            count += 1
        need(len(costs)==1,"Variable residual cost")
        out.append(dict(ids=sorted(test),orders=count,extra=costs.pop()))
    need(a.n+sum(t["extra"] for t in out)==94,"Wrong upper bound")
    return dict(guards=guards,residual=out)
