"""Buy a separating observation only when supported continuations disagree.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run47.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn rival continuations into experiments before committing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from random import Random
from links47 import require,masked_replay,checksum,transform,vote
from rivals47 import SIZE,SPAN,CAP,TAIL,build,select,ask,forecast,update
from measure46 import measure


def context(book,params):
    base,memory,_,rank = params
    cost,trail,_ = masked_replay(book[:SIZE],base[-1])
    edits = base[1][0][1:]
    def sign(a,s,f):
        return transform((vote(a,s),(a,1024+s,2048+f)),edits)
    xs = [sign(*r) for r in trail]
    ref,work,_ = select(xs,memory,rank)
    return xs,ref,cost+work+(len(edits)+1)*SIZE,trail,sign,len(edits)+1


def lookup(book,ctx,terms,plan,style,calendar):
    xs,seed,price,trail,sign,scale = ctx
    laws,expense,start = build(xs,seed,plan,style)
    calls = []
    def read(t,a):
        require(0<=t<SPAN and (not calls or t>calls[-1][0]) and a in (16,17),"invalid question")
        _,_,fees,sites = book[SIZE+t]
        calls.append((t,a,sites[a],fees[a]))
        return sign(a,sites[a],fees[a])
    prediction,report = ask(laws,plan,terms,read,style,calendar)
    require(len(calls)==report["used"] and len(calls)<=CAP+TAIL,"unpaid call")
    arms = [trail[-1][0]]+[a for t,a,s,f in calls]
    last = book[-1][2][arms[-1]]
    total = price+expense+SPAN+sum(report["work"].values())+scale*len(calls)
    total += sum(x[3] for x in calls)+last+len(arms)+sum(a!=b for a,b in zip(arms,arms[1:]))
    # Preselected schedules pay for calendar creation. Pseudorandom sampling
    # is counted in draws plus membership tests, not CPU instructions.
    if calendar is not None:
        total += len(calendar)*(2 if style=="random" else 1)+SPAN-TAIL
    pred = [prediction,SIZE+len(calls)+1,total,int(bool(prediction))]
    info = dict(trace=checksum([trail,calls,last]),start=start,make=expense,**report)
    return pred,info,calls,arms[-1]


def audit(book,ctx,terms,plan,style,calendar=None):
    pred,info,calls,a = lookup(book,ctx,terms,plan,style,calendar)
    sparse = [None]*len(book)
    for t,arm,s,f in calls:
        sparse[SIZE+t] = (None,None,{arm:f},{arm:s})
    sparse[-1] = (None,None,{a:book[-1][2][a]},None)
    require(lookup(sparse,ctx,terms,plan,style,calendar)[:2]==(pred,info),"clock leakage")
    return pred,info


def inherited(book,params,ctx):
    pri,meta,trail,calls,last = measure(book,*params)
    view = [None]*len(book)
    require(trail==ctx[3],"different seed")
    for t,(a,s,f) in enumerate(trail):
        view[t] = (None,None,{a:f},{a:s})
    for t,a,s,f in calls:
        view[t] = (None,None,{a:f},{a:s})
    view[-1] = (None,None,{last:book[-1][2][last]},None)
    require(measure(view,*params)[:2]==(pri,meta),"parent leakage")
    return pri,meta,calls


def refusal(ctx,plan,prev,calls):
    if not prev[0]:
        return prev
    xs,seed,_,_,sign,scale = ctx
    laws,expense,_ = build(xs,seed,(1,plan[1],plan[2]),"target")
    meter = Counter()
    for t,a,s,f in calls:
        laws = update(laws,t-SIZE,sign(a,s,f),meter)
    safe = forecast(laws,meter)
    if safe:
        from memory45 import project
        x,y = [dict(p=t[0],cycle=t[1]) for t in (safe,prev[0])]
        if any(project(x,i)!=project(y,i) for i in range(1,129)):
            safe = None
        meter["comparison"] += 256
    return [prev[0] if safe else None,prev[1],prev[2]+expense+sum(meter.values())+
            scale*len(calls),int(bool(safe))]


def compete(book,params,plan,coin):
    require(len(book)==SPAN+SIZE+1,"calendar")
    ctx = context(book,params)
    terms = params[2]
    rows,notes = {},{}
    before,archive,calls = inherited(book,params,ctx)
    rows["parent"] = before
    rows["veto"] = refusal(ctx,plan,before,calls)
    notes["parent"] = dict(trace=archive["trace"],early=archive["receipt"]["asks"])
    rows["active"],notes["active"] = audit(book,ctx,terms,plan,"target")
    k = notes["active"]["early"]
    ticks = SPAN-TAIL
    equal = set(Random(coin).sample(range(ticks),k))
    spread = {i*ticks//CAP for i in range(CAP)}
    for name,code,calendar in (
        ("double",plan,None),
        ("strict",(1,0,plan[2]),None),
        ("single",(0,plan[1],plan[2]),None),
        ("rotate",(plan[0],plan[1],0),None),
        ("random",plan,equal),
        ("spread",plan,spread)):
        rows[name],notes[name] = audit(book,ctx,terms,code,name,calendar)
    require(k==notes["random"]["early"],"unmatched early purchases")
    return dict(rows=rows,notes=notes)
