"""Identical forecast date, fixed or scheduled acquisitions over earlier jobs.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate reusable memory procedures from the predictions they make
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from random import Random

from link45 import (require, historical, halves, pick, masked_replay, extend, complete, propose,
                    transform, symbols, checksum, PREFIX, PRIMARY, FUTURE, b, run44)
from fork45 import recall, table, inquire
from induct44 import vote
from memory45 import packet, search, cost

FRESH = 4519000
COUNT = 48
LONG = PREFIX*16
WINDOW = 2*PREFIX
TAIL = 64
MODES = ("spread","consecutive","separate")


def orders(seed):
    for name,sides,_,_ in extend(seed,LONG+FUTURE):
        yield name,sides
        if name=="inverted":
            # A deliberately late unannounced intervention. No forecast metadata
            # or switch time enters any buyer.
            rng = Random(seed+90000)
            cut = rng.randrange(LONG-96,LONG-8)
            word = [rng.randrange(2) for _ in range(rng.randint(25,53))]
            yield "late", sides[:cut]+[word[t%len(word)] for t in range(len(sides)-cut)]


def parent(book, base):
    program, gate = base[1]
    bill, trail, g = masked_replay(book,base[-1])
    raw = g.export()
    stream = symbols(trail[:-1])
    if not complete(raw):
        obj = propose(stream,program,gate,base[-1])
        bill += obj["bill"]
        raw = obj["program"] or raw
    xs = [transform(row,program[1:]) for row in stream]
    return raw, xs, bill, int(bool(g.work["write"] or complete(raw))),checksum(trail)


def fixed(book, base, memory, tag):
    raw,xs,bill,wrote,trace = parent(book,base)
    n = len(book)
    parent_row = [raw,n,bill,wrote]
    extra = 0
    info = None
    added = raw
    if not complete(raw):
        info,extra = recall(xs,*memory)
        # An independent replay is charged for reading and transforming each
        # chosen observation even if it was used by the parent.
        extra += (len(base[1][0])+1)*len(xs)
        added = table(info) or raw
    entry = {tag+"44":parent_row,tag+"45":[added,n,bill+extra,int(wrote or complete(added))]}
    if tag=="short":
        for suffix,law in (("two",(0,*memory[0][1:])), ("uncut",(memory[0][0],1,0,0)),
                           ("full",(6,1,1,0))):
            candidate = raw
            work = 0
            if not complete(raw):
                cmp,work = recall(xs,law,memory[1])
                work += (len(base[1][0])+1)*len(xs)
                candidate = table(cmp) or raw
            entry[suffix] = [candidate,n,bill+work,int(wrote or complete(candidate))]
    return entry,info,trace


def schedule(book, base, memory, initial, mode):
    """Use a calendar with at most 640 paid jobs and no access on skipped ticks."""
    require(len(book)==WINDOW,"calendar")
    bill,trail,clock = masked_replay(book[:initial],base[-1])
    edits = base[1][0][1:]
    def reading(a,s,f):
        return transform((vote(a,s),(a,1024+s,2048+f)),edits)
    xs = [reading(*row) for row in trail]
    seed,work = recall(xs,*memory)
    log = []
    def query(t,a):
        time = initial+t
        require(time<WINDOW-1 and (not log or time>log[-1][0]),"not causal")
        _,_,fees,sites = book[time]
        log.append((time,a,sites[a],fees[a]))
        return reading(a,sites[a],fees[a])
    remaining = WINDOW-1-initial
    updated,receipt = inquire(seed,remaining,PREFIX-initial-1,TAIL,mode,query)
    # Pay the final job even though, as in the earlier trials, it is never fed.
    arm = log[-1][1] if log else trail[-1][0]
    last = book[-1][2][arm]
    price = bill+sum(row[3] for row in log)+last
    actions = [trail[-1][0]]+[row[1] for row in log]+[arm]
    switches = sum(a!=b for a,b in zip(actions,actions[1:]))
    # One unit per tick for the timer. Do not hide the cost of waiting.
    price += switches+len(actions)-1+work+receipt["work"]+remaining
    price += (len(edits)+1)*(initial+len(log))
    pred = table(updated,remaining)
    purchases = initial+len(log)+1
    require(purchases<=PREFIX and len(log)==receipt["used"],"overspend")
    return [pred,purchases,price,int(bool(pred))],dict(seed=seed,receipt=receipt,
               trace=checksum([trail,log,arm,last]),old_drafts=int(bool(clock.work["write"]))),trail,log


def audited(book, base, memory, initial, mode):
    result, evidence, trail, log = schedule(book,base,memory,initial,mode)
    visible = [None]*len(book)
    for i,(a,s,f) in enumerate(trail):
        visible[i] = (None,None,{a:f},{a:s})
    for i,a,s,f in log:
        visible[i] = (None,None,{a:f},{a:s})
    a = log[-1][1] if log else trail[-1][0]
    visible[-1] = (None,None,{a:book[-1][2][a]},None)
    again,proof,_,_ = schedule(visible,base,memory,initial,mode)
    require((result,evidence)==(again,proof),"skipped tick or unchosen arm influenced policy")
    return result,evidence


def diagnose(base, memory):
    # Old test observations are exposed diagnostics now. The learner never
    # receives which three failed, their labels or the graders' periods.
    archive,ref = run44.fetch("predict44")
    require(ref=="93e4fedc506e4fb6c55d60c41b0bad14102055ca50c08e71788785cadcd86a07","old predictions")
    code,rule,*_ = historical()
    rows = []
    for i,name in ((9,"word"),(31,"switch"),(36,"switch")):
        seed = 4483000+10*i
        _,book = pick(halves(seed,LONG,code,rule),dict(orders(seed))[name][:LONG])
        results,details,trace = fixed(book,base,memory,"long")
        before = archive["archive"][i]["16"+name]
        require(trace==before["trace"] and before["tables"]["child"][0] is None
                and results["long44"][0] is None,"old miss")
        rows.append(dict(i=i,kind=name,terms=results,details=details,trace=trace))
    return rows


def apply(base, memory, policy):
    code,rule,*_ = historical()
    records = []
    require(policy["mode"] in MODES,"unknown timetable")
    for i in range(COUNT):
        seed = FRESH+10*i
        material = halves(seed,LONG,code,rule)
        bag = {}
        for name,sides in orders(seed):
            _,book = pick(material,sides[:LONG])
            long,info,trace = fixed(book,base,memory,"long")
            short,obs,ref = fixed(book[-PREFIX:],base,memory,"short")
            terms = {**long,**short}
            evidence = {}
            for mode in MODES:
                terms[mode],evidence[mode] = audited(book[-WINDOW:],base,memory,policy["seed"],mode)
            bag[name] = dict(terms=terms,long=info,short=obs,trace=trace,tail=ref,queries=evidence)
        records.append(bag)
        if (i+1)%8==0:
            print("sealed decisions pending grading",i+1,flush=True)
    return records
