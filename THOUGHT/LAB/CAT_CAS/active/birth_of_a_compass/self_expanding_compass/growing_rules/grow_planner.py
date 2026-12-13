"""Detect exhaustion and construct priority or measurement products.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change the language of an acquisition policy after exhaustive failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-deck control experiments with a fixed public catalogue
"""
from itertools import combinations

from new_worlds import ROOT
from inquiry_base import check,ident
from inquiry_core import WORDS
from plan_inquiry import allowed,decide,measures,menu,split,value


class Builder:
    def __init__(self, device, patterns):
        self.d = device
        self.allowed = [i for i,q in enumerate(device.questions) if allowed(q[1],patterns)]
        self.live = tuple(range(len(device.roles)))
        self.cache = {}

    def options(self,ids,budget,span):
        key = ids,budget,span
        if key not in self.cache:
            d = self.d
            before = measures(d.roles,ids)
            usable = [i for i in self.allowed if d.questions[i][2]<=budget]
            choices = []
            for width in range(1,min(span,budget)+1):
                for action in combinations(usable,width):
                    price = sum(d.questions[i][2] for i in action)
                    if price>budget:
                        continue
                    bins = [ids]
                    for i in action:
                        bins = [child for live in bins for _,child in split(d.questions[i],live)]
                    if len(bins)<2:
                        continue
                    pieces = [measures(d.roles,live) for live in bins]
                    delta = tuple(x-sum(row[i] for row in pieces) for i,x in enumerate(before))
                    choices.append((action,delta,price))
            self.cache[key] = choices
        return self.cache[key]

    def build(self,program):
        span,order = program
        check(span in (1,2) and 1<=len(order)<=2 and
              all(0<=i<len(WORDS) for i in order),"Invalid expression")
        d = self.d
        cost = [0,0,0]
        pairs = 0
        def step(ids,budget,pending=()):
            nonlocal pairs
            answer = decide(d.roles,ids)
            if answer is not None:
                return ["output",[list(t) for t in answer]]
            if not pending:
                options = self.options(ids,budget,span)
                if not options:
                    cost[2] += 1
                    return ["unresolved",list(ids)]
                cost[0] += len(options)
                pairs += sum(len(a)>1 for a,b,p in options)
                def rank(item):
                    _,delta,price = item
                    return tuple(value(WORDS[k],delta,price) for k in order)
                pending = max(options,key=rank)[0]
            first = pending[0]
            q = d.questions[first]
            cost[1] += 1
            check(q[2]<=budget,"Read overdraft")
            return ["query",first,[[v,step(child,budget-q[2],pending[1:])]
                                   for v,child in split(q,ids)]]
        tree = step(self.live,d.budget)
        return dict(success=not cost[2],tree=tree,work=cost,pairs=pairs,scores=cost[0]*len(order))

    def obstruction(self):
        # Is the first legal action unavoidable under every function
        # of a single profile? Can its children be settled in one bit?
        options = self.options(self.live,self.d.budget,1)
        profiles = [(delta,p) for a,delta,p in options]
        same = len(set(profiles))==1
        dead = []
        if same:
            d = self.d
            first = d.questions[options[0][0][0]]
            balance = d.budget-first[2]
            check(balance in (0,1),"Unknown remaining depth")
            for _,live in split(first,self.live):
                if decide(d.roles,live) is not None:
                    continue
                if not any(all(decide(d.roles,group) is not None for _,group in split(q,live))
                           for j,q in enumerate(d.questions) if j in self.allowed and q[2]<=balance):
                    dead.append(list(live))
        return dict(profiles=profiles,tied=same,dead=dead,prune=bool(same and dead))


def grade(group,program):
    logs = [machine.build(program) for machine in group]
    return dict(program=program,solved=sum(row["success"] for row in logs),n=len(logs),
                partition_scores=sum(row["scores"] for row in logs),
                joint=sum(row["pairs"] for row in logs),trace=ident(logs)),logs


def propose(active,priorities,prune):
    span,order = active
    rank = sorted(range(len(WORDS)),key=lambda i:(-priorities[i],i))
    # Add a higher-priority criterion. Preserve the inherited one on ties.
    if len(order)<2 and not prune:
        for j in rank:
            if j not in order:
                yield (span,(j,*order))
    if span<2:
        yield (2,order)
        for k in reversed(range(len(order))):
            for j in rank:
                if j not in order:
                    yield (2,order[:k]+(j,)+order[k+1:])
        for j in rank:
            if j not in order or len(order)>1:
                yield (2,(j,))


def adapt(training,holdouts,active,priorities,patterns):
    group = [Builder(d,patterns) for d in training]
    start,logs = grade(group,active)
    log = dict(start=start,trigger=None,trials=[],proposal_order=ident([v.hex() for v in priorities]),
               prediction=None,validation=[],admit=False)
    if start["solved"]==len(training):
        return active,log
    best,high = active,start["solved"]
    for i,(machine,old) in enumerate(zip(group,logs,strict=True)):
        if old["success"]:
            continue
        # No exact solver and no target action reach the fitting algorithm.
        tries = [machine.build((1,(j,))) for j in range(len(WORDS))]
        log.setdefault("search",[]).append(dict(at=i,solved=sum(t["success"] for t in tries),
            work=sum(t["scores"] for t in tries),trace=ident(tries)))
        if any(t["success"] for t in tries):
            continue
        why = machine.obstruction()
        log["trigger"] = dict(catalogue=vars(machine.d),at=i,failure=old,
                              roots=[t["tree"][1] for t in tries],diagnosis=why)
        for program in propose(active,priorities,why["prune"]):
            info,_ = grade(group,program)
            log["trials"].append(info)
            if info["solved"]>high:
                best,high = program,info["solved"]
            if high==len(training):
                break
        break
    if log["trigger"] is None:
        # An available rule can do it. Try scalar search before changing the language.
        for j in range(len(WORDS)):
            info,_ = grade(group,(1,(j,)))
            log["trials"].append(info)
            if info["solved"]>high:
                best,high = (1,(j,)),info["solved"]
    if high<=start["solved"]:
        return active,log
    log["prediction"] = dict(candidate=best,claim="Improve new coverage and retain old validation wins")
    accept = True
    for k,panels in enumerate(holdouts):
        machines = [Builder(d,patterns) for d in panels]
        previous,old = grade(machines,active)
        candidate,new = grade(machines,best)
        losses = sum(a["success"] and not b["success"] for a,b in zip(old,new,strict=True))
        log["validation"].append(dict(before=previous,after=candidate,losses=losses))
        accept &= not losses if k+1<len(holdouts) else candidate["solved"]>previous["solved"]
    log["admit"] = accept
    return (best if accept else active),log
