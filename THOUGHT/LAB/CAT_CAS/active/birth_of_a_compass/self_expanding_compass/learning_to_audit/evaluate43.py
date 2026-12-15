"""Keep discovery, evidence reconstruction and cold follow-up scoring separate.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json

from books43 import b, halves, historical, pick, join, peers, require
from worlds43 import SEED, BAGS, PREFIX, FUTURE, PRIMARY, STRESS, orders, external, paired
from practice43 import replay, clean, RAW, RESET, SIMPLE
from witness43 import reference, symbol
from revision42 import Revision


def checksum(obj):
    return sha256(json.dumps(obj,separators=(",",":")).encode()).hexdigest()


def older(book,policy,params,seed):
    controller = Revision(params,seed+3)
    cost = 0
    for t,(_,_,fees,sites) in enumerate(book):
        a = controller.arm
        cost += fees[a]
        if t+1<len(book):
            x = b.vote(policy[0],a,sites[a])
            cost += int(controller.advance(x,fees[a])!=a)
    return cost+sum(controller.work.values())


def audited(book,censor,instruction,live=None):
    cost,trail,g,work = replay(book,censor,instruction)
    # Repeat with only purchased fees and sites. Different requests will fail.
    visible = [(None,None,{a:p},{a:s}) for a,s,p in trail]
    c2,t2,g2,w2 = replay(visible,censor,instruction)
    require((c2,t2,g2.events,w2)==(cost,trail,g.events,work),"masked trace")
    xs = [clean(censor,a,s,p) for a,s,p in trail[:-1]]
    predicted,events,bill,table = reference(xs,instruction)
    require(g.events==events and g.work==bill and g.export()==table,"reference mismatch")
    arms = [17]
    for value in predicted:
        arms.append(16+int(value>0) if value else arms[-1])
    require(arms==[a for a,_,_ in trail] and
            b.bill(book,arms)+sum(work.values())-len(xs)==cost,"action replay")
    if live:
        jobs,code,rule = live
        for job,(arm,s,f) in zip(jobs,trail,strict=True):
            require(b.live(job,arm,code,rule)==(f,s),"live selected search")
    writes = [e for e in events if e[1]=="write"]
    return cost,dict(program=table,trace=checksum(trail),actions=checksum(arms),
                     writes=len(writes),drops=work["drop"],work=dict(work),
                     last=writes[-1] if writes else None,
                     distinct=len({(e[2],e[3]) for e in writes}),events=checksum(events))


def discover(censor,inst,empirical):
    code,rule,policy,params = historical()
    w30,w31 = peers()
    archive = []
    for i in range(BAGS):
        seed = SEED+10*i
        dataset = halves(seed,PREFIX,code,rule)
        current = {}
        for kind,sides in orders(seed):
            jobs,book = pick(dataset,sides[:PREFIX])
            scores = external(book,policy,params,w30,w31)
            scores["reader42"] = older(book,policy,params,seed)
            trials = {}
            for k,c,p in (("learn",censor,inst),("reset",censor,RESET),
                          ("simple",censor,SIMPLE),("raw",RAW,inst),
                          ("forced",empirical,inst),("enabled",empirical,inst[:3]+(1,))):
                live = (jobs,code,rule) if k=="learn" else None
                scores[k],trials[k] = audited(book,c,p,live)
            scores["frozen"] = replay(book,censor,None)[0]
            current[kind] = dict(cost=scores,trials=trials)
        archive.append(current)
    return archive


def followup(table,sides,jobs,book,code,rule):
    if not table:
        return dict(present=0,complete=0,exact=0,verified=0,cost=join(book))
    p,cycle = table
    require(p in (-1,1) and 0<len(cycle)<=56 and all(x in (-1,0,1) for x in cycle),"table")
    # Position zero in the export forecast the last job of the prefix.
    # No observation on that job or the suffix participates in the rule.
    signals = [symbol(0,cycle,p,t+1) for t in range(FUTURE)]
    complete = 0 not in cycle
    exact = complete and all(x==2*y-1 for x,y in zip(signals,sides,strict=True))
    if not complete:
        return dict(present=1,complete=0,exact=0,verified=0,cost=join(book))
    arms = [16+int(x>0) for x in signals]
    fee = b.bill(book,arms)+1
    for arm,job,row in zip(arms,jobs,book,strict=True):
        require(b.live(job,arm,code,rule)==(row[2][arm],row[3][arm]),"follow-up")
    return dict(present=1,complete=1,exact=int(exact),verified=int(exact and fee<join(book)),
                cost=fee)


def grade(archive):
    require(len(archive)==BAGS,"bag count")
    code,rule,*_ = historical()
    buckets = defaultdict(Counter)
    results,totals,paired_data = [],defaultdict(Counter),[]
    for i,bag in enumerate(archive):
        seed = SEED+10*i
        # New rows. No teaching signal passes back to the frozen procedure.
        h = halves(seed+2,FUTURE,code,rule)
        combined,rows = Counter(),{}
        for kind,sides in orders(seed):
            part = bag[kind]
            primary = kind in PRIMARY
            if primary:
                combined.update(part["cost"])
            totals[kind].update(part["cost"])
            future = sides[PREFIX:]
            jobs,book = pick(h,future)
            scores = {}
            for k,z in part["trials"].items():
                scores[k] = result = followup(z["program"],future,jobs,book,code,rule)
                for scope in ([kind,"primary"] if primary else [kind]):
                    cell = buckets[scope+"/"+k]
                    cell.update(result)
                    cell.update(streams=1,writes=z["writes"],drops=z["drops"],
                                multiple=int(z["distinct"]>1),any_write=int(z["writes"]>0),
                                join=join(book),prefix=part["cost"][k])
            rows[kind] = scores
        results.append(rows)
        paired_data.append(combined)
    totals["primary"] = sum(paired_data,Counter())
    return dict(costs=totals,follow=buckets,comparisons=paired(paired_data),rows=results)
