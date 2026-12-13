"""Verify true continuations and conditional replies without using local profile predictions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use predicted replies to distinguish indistinguishable continuations and anonymous ports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter,defaultdict
from dataclasses import replace
from functools import lru_cache
from random import Random

from continuation_device import (basis_for,check,device,extension,ident,layout,public,space)
from plan_replies import dictionary
from reader_bank import ALL,ODD,acquire,compose,fastmenu
from switch_width import circuit,run_gate
from measure_value import observe_trial
from ceiling import analyze


def raw_words(w):
    return [sum((1-(x&1))<<j for j,x in enumerate(row)) for row in zip(*w.decks,strict=True)]


@lru_cache(None)
def cut(m):
    return sum(((x&m).bit_count()&1)<<x for x in range(1024))


def partitions(ms):
    # Three two-against-two unions, normalized at word zero.
    return tuple(sorted(cut(m) for m in ms))


def normal(col,full):
    return col^full if col&1 else col


def columns(words,ms,tables):
    keys = [sum(((x&m).bit_count()%2)<<j for j,m in enumerate(ms)) for x in words]
    check(set(keys)==set(range(8)),"Missing input")
    return tuple(sum(((table>>x)&1)<<j for j,x in enumerate(keys)) for table in tables)


def realizes(cells,head,cuts,full):
    # With one balanced pure head, either remaining question may
    # separate the two complete cells in each branch independently.
    for half in (head,full^head):
        a,b = [cell for cell in cells if cell&half]
        if not any((q&half) in (a,b) for q in cuts):
            return False
    return True


@lru_cache(None)
def compiled(tables):
    out = []
    for t in tables:
        proposal = dict(support=[0,1,2],table=[[i,t>>i&1] for i in range(8)])
        program = circuit(proposal)
        values = [run_gate(program,x) for x in range(8)]
        check(all(v==t>>i&1 for i,v in enumerate(values)),"Bad switch")
        out.append(values)
    return out


def physical(w,ms,tables,key):
    bank,cost = compose(w,ms,True)
    addr = [q[1] for q in fastmenu(bank).questions]
    lookup = compiled(tables)
    rng = Random(key)
    trace = []
    decks = [[],[],[]]
    for row in zip(*bank.decks,strict=True):
        signed = [acquire(d,t,rng.getrandbits(128)) for d,t in zip(row,addr,strict=True)]
        code = sum(int(v<0)<<i for i,(v,_) in enumerate(signed))
        confirmations = []
        for dest,table,tap in zip(decks,lookup,addr,strict=True):
            val = table[code]
            deck = ODD[tap] if val else ALL^ODD[tap]
            measured = acquire(deck,tap,rng.getrandbits(128))
            check(int(measured[0]<0)==val,"Output changed")
            dest.append(deck)
            confirmations.append(measured)
        trace.append((signed,confirmations))
    z = replace(bank,decks=tuple(tuple(d) for d in decks))
    trial = observe_trial(z,key)
    check(analyze(z)([0,1,2])[1]==trial["won"],"Planner drift")
    planner = sum(report["queries"] for report in trial["receipts"] if report is not None)
    counts = dict(inputs=cost["inputs"],intermediate=cost["checks"],reread=len(trace)*3,
                  outputs=len(trace)*3,planner=planner)
    return trial["won"],counts,ident([cost,ident(trace),trial])


class Panel:
    def __init__(self,spec,r,seed):
        self.spec = spec
        self.seed = seed
        self.n = n = 4**r
        self.full = (1<<(2*n))-1
        self.sample = range(n if r<=2 else (8 if r==3 else 4))
        self.cache = {}
        self.audit = {}
        self.costs = Counter()
        cal = public(seed,r)
        check(spec["source"]==ident(vars(cal)) and spec["rank"]==r,"Different public relation")
        masks,bins,taps,names = layout(seed,r)
        hidden = [b[-1] for b in bins]
        Random(seed+150192).shuffle(hidden)
        check(not set(raw_words(cal))&set(hidden),"Calibration overlap")
        self.full_rows = all_rows = (1<<len(hidden))-1
        self.devices,self.cells,self.pure = [],[],defaultdict(list)
        # Work in generator coordinates first. Match by equivalence on
        # the entire input domain, independently of device row order.
        actual = {}
        for u in space(masks[2:]):
            for v in space(masks[2:]):
                x,y = masks[0]^u,masks[1]^v
                actual[partitions((x,y,x^y))] = (x,y)
        check(len(actual)==n,"Duplicate ground truth")
        match = []
        for j in range(n):
            x,y = actual.pop(partitions(extension(spec,j)))
            match.append((x,y))
            answers = [names[((a&x).bit_count()%2)+2*((a&y).bit_count()%2)] for a in hidden]
            w = device(list(zip(hidden,answers,strict=True)),taps)
            check(raw_words(w)==hidden,"Deployment changed")
            self.devices.append(w)
            cells = [sum(1<<i for i,z in enumerate(answers) if z==k) for k in range(4)]
            check(all(c.bit_count()==1<<r for c in cells),"Unbalanced answers")
            self.cells.append(cells)
            for other in cells[1:]:
                self.pure[normal(cells[0]|other,all_rows)].append(j)
        self.link = ident([match,[ident(vars(w)) for w in self.devices]])
        self.words = raw_words(self.devices[0])
        check(not actual and len(self.devices)==n,"Missing continuation")

    def menu(self,act):
        return basis_for(self.spec,act),dictionary()["entries"][act[3]]["tables"]

    def replies(self,act):
        if tuple(act) in self.cache:
            return self.cache[tuple(act)]
        cols = columns(self.words,*self.menu(act))
        qs = [normal(col,self.full_rows) for col in cols]
        check(len(set(qs))==3 and 0 not in qs,"Bad partition")
        # Two binary queries give at most four leaves. An exact
        # answer requires a pure first cut grouping two labels on
        # each side. Such cuts attain the maximum split score.
        good = defaultdict(list)
        for q in qs:
            for j in self.pure.get(q,()):
                good[j].append(q)
        exclusive = joint = 0
        for j,heads in good.items():
            if len(heads)>1:
                joint |= 3<<(2*j)
            elif realizes(self.cells[j],heads[0],qs,self.full_rows):
                exclusive |= 1<<(2*j)
        cuts = (self.full^(joint|exclusive|(exclusive<<1)),exclusive<<1,exclusive,joint)
        self.cache[tuple(act)] = cuts
        return cuts

    def measure(self,act,j,pin):
        key = (j,*act)
        if key in self.audit:
            return
        bits,cost,proof = physical(self.devices[j],*self.menu(act),ident([pin,self.seed,key]))
        cuts = self.replies(act)
        for h in range(2):
            code = 2*bits[h]+bits[1-h]
            check(cuts[code]>>(2*j+h)&1,"Measured reply contradicts partition")
        self.costs.update(cost)
        self.audit[key] = (bits,proof)

    def evidence(self):
        return dict(ground_truth=self.link,verified=len(self.cache),sample=list(self.sample),
                    menus=len(self.audit),cost=self.costs,restored=sum(self.costs.values()),
                    receipts=ident(sorted(self.audit.items())))
