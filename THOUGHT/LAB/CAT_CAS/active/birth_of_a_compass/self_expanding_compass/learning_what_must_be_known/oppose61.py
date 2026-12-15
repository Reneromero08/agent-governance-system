"""Ask the inverse for the cheapest way its own forecast could be wrong.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from collections import Counter
from random import Random
from itertools import combinations
from math import comb
import sys
from source61 import HERE,require,seal,pin,fetch
from writer61 import load
from transfer61 import topology,Book,READER

MENU = 12
BUDGET = 4


def case(gen,n,m,t,k,seed):
    # Keep the original prefix of distinct triples. Extra instruments
    # are separate from the targets and all their values stay hidden.
    _,data = gen(n,4*(m+t+MENU),0.,seed)
    triples = list(dict.fromkeys(tuple(row[:3]) for row in data))[:m+t+MENU]
    require(len(triples)==m+t+MENU,"network size")
    values = set(Random(seed+71291).sample(range(n),k))
    atoms = [sum(1<<j for j,q in enumerate(triples) if i in q) for i in range(n)]
    signs = sum((len(values.intersection(q))%2)<<j for j,q in enumerate(triples))
    ok = Random(seed+77323)
    reliable = sum(int(ok.randrange(4)!=0)<<(m+t+j) for j in range(MENU))
    return atoms,signs,reliable


def witness(book,mask,y,target,remaining,k,code,work):
    def infer(seen,labels):
        work["calls"] += 1
        cost,items = book.solve(seen,target|remaining,labels,k,code,work,True) or (None,())
        return cost,items
    low,items = infer(mask,y)
    require(items,"no program")
    first = items[0]
    for other in items[1:]:
        if (first^other)&target:
            return first,other,low,low
    # Every explanation with another forecast must disagree on
    # at least one bit. Demand it and use the very same program.
    left = target
    while left:
        bit = left&-left
        left -= bit
        cost,alt = infer(mask|bit,y|((~first)&bit))
        if alt:
            require(cost>low and (first^alt[0])&bit,"weak opposition")
            return first,alt[0],low,cost
    return first,None,low,None


def play(atoms,m,t,k,code,reply,directed):
    work = Counter()
    seen = (1<<m)-1
    target = ((1<<t)-1)<<m
    menu = ((1<<MENU)-1)<<(m+t)
    book = Book(atoms,m+t+MENU,work)
    y = reply(seen)
    trace = []
    while True:
        a,b,c,d = witness(book,seen,y,target,menu,k,code,work)
        trace.append([seen,y,a,b,c,d])
        if b is None or len(trace)>BUDGET:
            return trace,work
        available = menu
        if directed:
            clash = (a^b)&menu
            if clash:
                available = clash
        probe = available&-available
        menu -= probe
        bit = reply(probe)
        if bit is not None:
            y |= bit
            seen |= probe


def replay(atoms,m,t,k,code,signs,ok,directed,worlds):
    target = ((1<<t)-1)<<m
    first = (1<<m)-1
    offered = ((1<<MENU)-1)<<(m+t)
    questions = []
    def reply(probe):
        if not questions:
            require(probe==first,"initial")
        else:
            require(probe.bit_count()==1 and probe&offered and probe not in questions,"wire")
        questions.append(probe)
        return signs&probe if probe==first or ok&probe else None
    trace,work = play(atoms,m,t,k,code,reply,directed)
    require(len(trace)==len(questions)<=BUDGET+1,"budget")
    history = []
    live = worlds
    erased = 0
    slots = offered
    mask = first
    for i,(seen,y,a,b,c,d) in enumerate(trace):
        if i:
            probe = questions[i]
            slots ^= probe
            mask |= probe&ok
            erased += int(not probe&ok)
        require(mask==seen and y==mask&signs,"receipt")
        live = [(cost,p) for cost,p in live if p&seen==y]
        outcomes = {p&target for cost,p in live}
        require(live and ((b is None)==(len(outcomes)==1)),"forced vs exhaustive")
        require(min(cost for cost,p in live)==c and
                (c,a) in {(cost,p&(target|slots)) for cost,p in live},"false lead")
        if b is not None:
            require((a^b)&target and
                    (d,b) in {(cost,p&(target|slots)) for cost,p in live},"false rival")
        else:
            require((a&target)==(signs&target),"false commitment")
        history.append(int(b is None))
    return dict(questions=questions,trace=trace,work=work,erased=erased,certified=history[-1])


def complete_menu(worlds,m,t,reply):
    # Strong ASK-01 style control with an exhaustive posterior. Compare
    # predictions only across different future decisions. Break ties
    # by total indistinguishable pairs and then wire order.
    target = ((1<<t)-1)<<m
    probes = [1<<(m+t+i) for i in range(MENU)]
    choices = []
    visits = 0
    rows = [p for d,p in worlds]
    for step in range(BUDGET+1):
        if len({p&target for p in rows})==1:
            return rows[0]&target,choices,visits
        if step==BUDGET:
            break
        def cost(q):
            nonlocal visits
            visits += len(rows)
            mixed = Counter((p&target,bool(p&q)) for p in rows)
            general = Counter(bool(p&q) for p in rows)
            total = sum(x*x for x in general.values())
            return total-sum(x*x for x in mixed.values()),total
        probe = min(probes,key=cost)
        answer = reply(probe)
        choices.append([probe,answer])
        probes.remove(probe)
        if answer is not None:
            rows = [p for p in rows if p&probe==answer]
    return None,choices,visits


def audit(gen,n,m,t,k,seed,code):
    atoms,signs,ok = case(gen,n,m,t,k,seed)
    seen = (1<<m)-1
    y = signs&seen
    # Independent verifier. No changes, solution list, erasure mask
    # or unpurchased answer is sent to play.
    worlds = []
    for d in range(k+1):
        for action in combinations(atoms,d):
            p = 0
            for x in action:
                p ^= x
            if p&seen==y:
                worlds.append((d,p))
    target = ((1<<t)-1)<<m
    cheap = {p&target for d,p in worlds if d==worlds[0][0]}
    stats = Counter(n=1,short_correct=int(cheap=={signs&target}),
                    short_wrong=int(len(cheap)==1 and signs&target not in cheap))
    outcomes = {}
    for key in ("directed","next"):
        results = replay(atoms,m,t,k,code,signs,ok,key=="directed",worlds)
        outcomes[key] = results
        stats[key] += results["certified"]
        stats[key+"_paid"] += len(results["questions"])-1
        stats[key+"_erased"] += results["erased"]
        stats[key+"_calls"] += results["work"]["calls"]
        stats[key+"_work"] += sum(results["work"].values())
        for step in range(BUDGET+1):
            stats[key+"_at_"+str(step)] += int(results["certified"] and len(results["trace"])<=step+1)
    a,b = (r["certified"] for r in outcomes.values())
    stats.update(gained=int(a>b),lost=int(a<b),rescued=stats["short_wrong"]*a)
    def read(q):
        require(q.bit_count()==1 and q&(((1<<MENU)-1)<<(m+t)),"wrong instrument")
        return signs&q if ok&q else None
    cert,queries,visits = complete_menu(worlds,m,t,read)
    require(cert is None or cert==signs&target,"menu error")
    stats.update(menu=int(cert is not None),menu_paid=len(queries),
                 menu_checks=visits,enumerated=sum(comb(n,i) for i in range(k+1)))
    outcomes["menu"] = [cert,queries,visits]
    return stats,outcomes


def run(mode):
    code,*_,key = load()
    require(key==READER,"reader")
    gen = topology()
    record = {}
    totals = {}
    for n,m,t,k,offset,count in [(12,9,9,4,61206050,128),(16,18,14,5,61206050,128),
                                (14,13,10,4,61512030,64),(17,17,12,5,61512030,64)]:
        data = Counter()
        rows = []
        for i in range(count):
            stats,result = audit(gen,n,m,t,k,offset+n*1000+i,code)
            data.update(stats)
            rows.append(result)
        print("counter",n,dict(data),flush=True)
        record[str(n)] = rows
        totals[str(n)] = data
    seal("oppose61",dict(code=pin(HERE/"oppose61.py"),reader=key,transfer=fetch("transfer61")[1],
                         totals=totals,record=record),mode)


if __name__=="__main__":
    run(sys.argv[1])
