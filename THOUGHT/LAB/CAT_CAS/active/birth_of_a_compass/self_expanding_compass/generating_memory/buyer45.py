"""Keep the frozen question scheduler. Change which arm asks each question.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B pair45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a measurement rule by simulating opposing answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter

from link45 import masked_replay, transform, require, checksum, PREFIX
from trial45 import TAIL, vote, audited
from fork45 import recall, inquire, table
from auditor45 import audit_seed, reach
from synthesize45 import act


def buy(book,base,memory,terms,initial,style):
    bill,trail,_ = masked_replay(book[:initial],base[-1])
    edits = base[1][0][1:]
    def reading(a,s,f):
        return transform((vote(a,s),(a,1024+s,2048+f)),edits)
    xs = [reading(*row) for row in trail]
    seed,expense = recall(xs,*memory)
    span = len(book)-initial-1
    visits = Counter()
    log = []
    def query(t,default):
        require(0<=t<span and (not log or t>log[-1][0]),"illegal visit")
        q,j = divmod(t,len(seed["cycle"]))
        v = visits[j]
        require(default==16+v%2,"scheduler changed")
        visits[j] += 1
        if style=="compiled":
            a = act(terms,seed["p"],q,v)
        elif style=="pairs":
            a = 16+((v//2)%2)
        elif style=="fixed":
            a = 16
        else:
            require(style in ("old","spread"),"unknown style")
            a = default
        _,_,fees,sites = book[initial+t]
        log.append((t,a,sites[a],fees[a]))
        return reading(a,sites[a],fees[a])
    mode = "spread" if style=="spread" else "separate"
    final,receipt = inquire(seed,span,PREFIX-initial-1,TAIL,mode,query)
    arm = log[-1][1] if log else trail[-1][0]
    last = book[-1][2][arm]
    price = bill+sum(row[3] for row in log)+last
    actions = [trail[-1][0]]+[row[1] for row in log]+[arm]
    price += sum(a!=b for a,b in zip(actions,actions[1:]))+len(actions)-1
    price += expense+receipt["work"]+span+(len(edits)+1)*(initial+len(log))
    # Packing inputs and testing terms. Credit the incumbent and simple
    # controls with the existing per-query accounting even for paired arms.
    code_work = (5+2*len(terms))*len(log) if style=="compiled" else 0
    pred = table(final,span)
    paid = initial+len(log)+1
    require(paid<=PREFIX and receipt["used"]==len(log),"budget")
    audit = Counter(no_seed=int(seed is None),conflict=receipt["conflict"],
                    code_work=code_work,asks=receipt["asks"],fills=receipt["fills"])
    if seed and final:
        gaps = audit_seed(seed["cycle"],seed["p"],[(t,a) for t,a,_,_ in log])
        audit.update(gaps=len(gaps))
        for j,vs in gaps.items():
            cover = reach(vs,seed["p"])
            if style=="compiled":
                require(abs(cover[0]-cover[1])<=1,"unbalanced choices")
            if not final["cycle"][j]:
                audit.update(blanks=1,one_sided=int(len(vs)>=2 and min(cover)==0),
                             starved=int(len(vs)<2),both=int(min(cover)>0))
    trace = checksum([trail,[(initial+t,a,s,f) for t,a,s,f in log],arm,last])
    return ([pred,paid,price+code_work,int(bool(pred))],dict(trace=trace,**audit),trail,log,arm)


def verify(book,base,memory,terms,initial,style):
    output,meta,trail,log,arm = buy(book,base,memory,terms,initial,style)
    view = [None]*len(book)
    for t,(a,s,f) in enumerate(trail):
        view[t] = (None,None,{a:f},{a:s})
    for t,a,s,f in log:
        view[t+initial] = (None,None,{a:f},{a:s})
    view[-1] = (None,None,{arm:book[-1][2][arm]},None)
    require((output,meta)==buy(view,base,memory,terms,initial,style)[:2],"unpaid information")
    if len(book)==1280 and style in ("old","spread"):
        before,record = audited(book,base,memory,initial,"separate" if style=="old" else style)
        require(before==output and meta["trace"]==record["trace"],"changed reference controller")
    return output,meta
