"""Insert saved levels one at a time. No old triple can change on arrival.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh stream242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover islands of possible probe 7 conflicts on each arrival without sorting
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from itertools import pairwise
from random import Random

from bound235 import load, pins
from compass_lazy import Directory, Local, borrow, DONE, NEW
from lazy242 import tags, stats
from partial242 import Archive, Meter, WIDTH
from peel227 import mode, encoded, save, digest, need


class Arrivals(Directory):
    """Append only. No first-site data or postings for absent rows."""
    def __init__(self,n,width):
        super().__init__(None,0,width)
        self.boxes = [None]*n
        self.examined = set()

    def insert(self,i,box):
        need(self.boxes[i] is None, "Repeated arrival")
        self.boxes[i] = box
        self.examined.clear()
        lo,hi = box
        for c in range(lo//self.width,hi//self.width+1):
            self.cells.setdefault(c,[]).append(i)

    def near(self,box):
        for j in super().near(box):
            self.examined.add(j)
            yield j


class Online:
    def __init__(self,column,width,probe):
        self.directory = Arrivals(len(column),width)
        self.reader = Local(column,width,probe,self.directory)
        self.parts = {}
        for i in self.reader.ids:
            column[i] |= DONE  # Unavailable until the arrival callback.

    def add(self,i):
        r = self.reader
        need(i in r.ids and r.tags[i]&DONE, "Bad arrival")
        r.tags[i] &= NEW
        self.directory.insert(i,r.probe(i,1))
        self.parts[i] = frozenset([i])
        while True:
            # Once any member is reached, its entire prior component joins.
            groups = {self.parts[i]}
            for (_,j,k),certain in r.candidates(i):
                if certain:
                    groups.update((self.parts[j],self.parts[k]))
            witness = next((t for t,_ in r.candidates(i)
                            if any(self.parts[j] not in groups for j in t[1:])),None)
            if witness is None:
                break
            r.refine(witness)
        combined = frozenset().union(*groups)
        for j in combined:
            self.parts[j] = combined
        return combined,sum(len(g)>1 for g in groups)


def schedules(n):
    seq = list(range(n))
    yield "chronological",seq
    yield "reverse",seq[::-1]
    rng = Random(242)
    for k in range(76):
        yield f"shuffle{k:02d}",rng.sample(seq,n)
    for k in seq:
        yield f"last{k:02d}",[i for i in seq if i!=k]+[k]


def stream(a,order):
    arrived = set()

    def restricted(i,k):
        need(i in arrived,"Read a future row")
        return a.read(i,k)

    m = Meter(restricted)
    log = []
    with borrow(tags(a.n)) as column:
        live = Online(column,WIDTH,m.probe)
        for i in order:
            arrived.add(i)
            start = len(m.calls)
            group,count = live.add(i)
            previous = live.directory.examined-{i}
            need(all(j in previous or j==i for j,_ in m.calls[start:]),"Nonlocal read")
            log.append(dict(arrival=i,group=sorted(group),old_groups_touched=count,
                            prior_boxes=len(previous),reads=len(m.calls)-start,
                            prior_reread=len({j for j,k in m.calls[start:]}-{i})))
        need(len(m.calls)==len(set(m.calls))==live.reader.price()[1], "Stream meter")
    return log


def oracle(active,triples):
    # Independent reference. Rebuild from scratch only after all streams end.
    parts = {i:{i} for i in active}
    for a,b,c in triples:
        if a in active and b in active and c in active:
            block = parts[a]|parts[b]|parts[c]
            for i in block:
                parts[i] = block
    return parts


def score(log,triples,x):
    previous = {}
    changed = []
    touched = []
    first,second = None,None
    for step,e in enumerate(log,1):
        i = e["arrival"]
        active = set(previous)|{i}
        now = oracle(active,triples)
        merged = set(e["group"])
        need(merged==now[i] and all(now[j]==(merged if j in merged else previous[j])
                                   for j in previous), "Bad prefix")
        n = len({min(g) for g in now.values() if len(g)>1})
        if n>=1 and first is None:
            first = step
        if n>=2 and second is None:
            second = step
        # Give a two-cut repair perfect answers at the inserted position.
        # It must retain every other old boundary. Count stale ones.
        order = sorted(active,key=lambda j:(x[j],j))
        flips = [(a,b) for a,b in pairwise(order) if i not in (a,b)
                 and b not in previous[a] and b in now[a]]
        if flips:
            changed.append(dict(step=step,arrival=i,old_cuts=flips))
        if e["old_groups_touched"]>=2:
            touched.append(i)
        previous = now
    return dict(total=sum(e["reads"] for e in log),first=first,second=second,
                stale=len(changed),stale_last=bool(changed and changed[-1]["step"]==len(log)),
                last_merges=log[-1]["old_groups_touched"],bridges=touched),changed

def run(write):
    with Archive() as a:
        logs = {key:stream(a,order) for key,order in schedules(a.n)}
    seal = digest(encoded(logs))
    print("Sealed all online logs",seal,flush=True)
    ref = load("mera242.json")
    triples = {tuple(i//2 for i in t) for t in ref["guard"]}
    cases = {}
    for name,log in logs.items():
        results,flips = score(log,triples,ref["x_ticks"])
        cases[name] = results
        if name=="chronological":
            chronological = dict(log=log,flips=flips)
            print(name,results,flips[:2])
    counts = dict(prefixes=sum(map(len,logs.values())),
                  stale=sum(v["stale"] for v in cases.values()),
                  shuffled=stats([v["total"] for k,v in cases.items() if k.startswith("shuffle")]),
                  last_stale=[int(k[4:]) for k,v in cases.items() if k.startswith("last") and v["stale_last"]],
                  last_merges=[int(k[4:]) for k,v in cases.items() if k.startswith("last") and v["last_merges"]>=2])
    for key in ("prior_boxes","prior_reread","reads"):
        counts[key] = stats([e[key] for log in logs.values() for e in log])
    need(seal==digest(encoded(logs)),"Stream changed")
    print(counts)
    src = pins("stream242.py","compass_lazy.py","partial242.py","lazy242.py","lazy242.json",
               "sample242.json","offset242.json","mera242.json","hop242.py")
    save("stream242.json",encoded(dict(inputs=src,seal=seal,cases=cases,
                                      chronological=chronological,counts=counts)),write)


if __name__=="__main__":
    run(mode())
