"""A prior first-site pass supplies order constraints. Live samples decide membership.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reliable242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test the cost of island recovery without selecting a winning start
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from functools import lru_cache
from itertools import combinations

from compass_lazy import Local, borrow, possible, sure
from lazy242 import tags
from partial242 import Meter, WIDTH
from peel227 import need
from stream242 import Online, oracle


def regions(n,edges):
    parts = oracle(range(n),edges)
    return [frozenset(ids) for j,ids in parts.items() if j==min(ids) and len(ids)>1]


def span(t,box):
    centers = [sum(box[i]) for i in t]
    return max(centers)-min(centers)


def links(box,roles,width):
    certain,open_edges = [],[]
    near = []
    for k,c in enumerate(box):
        peers = {j for j in range(k) if possible(c,box[j],width)}
        for j in sorted(peers):
            for i in sorted(peers & near[j]):
                if roles[i] or roles[j] or roles[k]:
                    t = i,j,k
                    solid = all(sure(box[p],box[q],width) for p,q in combinations(t,2))
                    (certain if solid else open_edges).append(t)
        near.append(peers)
    return certain,open_edges


def constraints(box,roles,width):
    """Discard the readings. Keep only Boolean relations among IDs."""
    n = len(box)
    solid,open_edges = links(box,roles,width)
    parts = oracle(range(n),solid)
    rules = []
    for ids in regions(n,solid+open_edges):
        local = [t for t in open_edges if t[0] in ids]
        bridges = [t for t in local if not parts[t[0]].issuperset(t)]
        internal = [t for t in local if t not in bridges]
        # A lone bridge has no competing bridge. Only the internal
        # ambiguities need a schedule on either side of that boundary.
        blocks = [ids]
        if len(bridges)==1:
            blocks = [frozenset(parts[i]) for i in sorted(ids) if i==min(parts[i])]
            bridges = []
        for block in blocks:
            hidden = [t for t in internal if t[0] in block]
            if not hidden and not bridges:
                continue
            paths = [t for t in solid if t[0] in block]
            earlier = []
            for t in bridges:
                deps = [u for u in bridges if set(u).intersection(t) and span(u,box)<span(t,box)]
                pairs = [(i,j) for i,j in combinations(t,2) if j in parts[i]]
                earlier.append((t,deps,pairs))
            rules.append((sorted(block),paths,hidden,earlier))
    return rules,dict(certain=len(solid),uncertain=len(open_edges),
                      internal=sum(len(h) for _,_,h,_ in rules))


def calibrate(n,read):
    def one(i,k):
        need(k==0,"Calibration saw more than one site")
        return read(i,k)
    meter = Meter(one)
    rules,counts = constraints([meter.probe(i,1) for i in range(n)],tags(n),WIDTH)
    need(meter.calls==[(i,1) for i in range(n)],"Calibration cost")
    return rules,dict(counts,samples=len(meter.calls))


class Planner:
    """Find a suffix compatible with the two prescribed arrivals."""
    def __init__(self,rules):
        self.rules = rules
        # Only subset feasibility under the saved relations can persist.
        self.allowed = lru_cache(32768)(self._allowed)

    def _allowed(self,c,present):
        _,paths,hidden,bridges = self.rules[c]
        parts = oracle(present,paths)
        for t in hidden:
            if present.issuperset(t) and not parts[t[0]].issuperset(t):
                return False
        for t,deps,pairs in bridges:
            if present.issuperset(t):
                if any(not present.issuperset(u) for u in deps):
                    return False
                if any(j not in parts[i] for i,j in pairs):
                    return False
        return True

    def _schedule(self,c,block,fixed,tail):
        # Remove a possible last arrival. No calls to a wave or gas reader.
        failed = set()
        def peel(active):
            if active==fixed:
                return ()
            if active in failed:
                return None
            for i in reversed(tail):
                if i not in active:
                    continue
                earlier = active-{i}
                if self.allowed(c,earlier):
                    prefix = peel(earlier)
                    if prefix is not None:
                        return prefix+(i,)
            failed.add(active)
            return None
        return peel(block)

    def arrange(self,request):
        need(sorted(request)==list(range(len(request))),"Invalid request")
        replace = {}
        failed = []
        for c,(ids,_,_,_) in enumerate(self.rules):
            block = frozenset(ids)
            fixed = block.intersection(request[:2])
            tail = [i for i in request[2:] if i in block]
            seq = self._schedule(c,block,fixed,tail)
            if seq is None:
                failed.append(c)
            else:
                replace.update(zip(tail,seq,strict=True))
        order = [replace.get(i,i) for i in request]
        need(order[:2]==request[:2] and sorted(order)==sorted(request),"Schedule drift")
        return order,failed


class Closest(Local):
    """Resolve narrower midpoint spans first, without changing the tests."""
    def candidates(self,i):
        return iter(sorted(super().candidates(i),key=lambda item:span(item[0],self.box)))


def run_live(n,read,choose,closest):
    active = set()
    def sensor(i,k):
        need(i in active,"Future read")
        return read(i,k)
    meter = Meter(sensor)
    log = []
    size = 1
    with borrow(tags(n)) as column:
        live = Online(column,WIDTH,meter.probe)
        if closest:
            live.reader = Closest(column,WIDTH,meter.probe,live.directory)
        for _ in range(n):
            i = choose(size)
            need(0<=i<n and i not in active,"Bad arrival")
            active.add(i)
            at = len(meter.calls)
            group,_ = live.add(i)
            size = len(group)
            calls = meter.calls[at:]
            need(calls and calls[0]==(i,1),"Unpaid arrival")
            log.append((i,tuple(sorted(group)),calls))
        need(len(meter.calls)==len(set(meter.calls))==live.reader.price()[1],"Meter")
    return log
