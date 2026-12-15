"""Independent replay of every buyer with only selected receipts and one terminal fee.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader and anonymous chronologies of paid signs and blanks
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run50.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent clocks from distances that contradict the inherited hypothesis family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from functools import lru_cache
from types import FunctionType
from blind50 import require,checksum
from bridge49 import paid,read
from meter49 import policy
from grow50 import extend,GUARD,OLD_CAP
from fit50 import LIMIT_PAID

CAPS = dict(learned=LIMIT_PAID,guard=OLD_CAP,prior=OLD_CAP,testonly=OLD_CAP,memo=LIMIT_PAID,
            double=LIMIT_PAID,broad=LIMIT_PAID,eager=LIMIT_PAID,cautious=LIMIT_PAID,short=OLD_CAP)


def make(style,feature,learner,params,level,fixed):
    cap = CAPS[style]
    if style in ("prior","guard"):
        return policy,(learner,params,cap,feature,False,0 if style=="prior" else GUARD)
    def run(program,terms,observe,budget,method,coin):
        require((budget,method,coin)==(cap,"compiled",0),"protocol")
        return extend(program,terms,observe,cap,level,style,fixed)
    # Keep all access and billing in the historical meter. Override only
    # the acquisition function in a private namespace.
    meter = FunctionType(policy.__code__,dict(policy.__globals__,play=run))
    return meter,(learner,params,cap,feature,False,GUARD)


def replay(fn,args,trail,last):
    sparse = {}
    for t,a,s,f,ask,v,k in trail:
        sparse[t,a,None] = s,f
        if ask:
            sparse[t,a,args[3][:2]] = v,k
    tail = {trail[-1][1]:last}
    result = fn(*args,lambda t,a,j:sparse.pop((t,a,j)),tail.pop)
    require(not sparse and not tail,"unused receipts")
    return result


def compare(jobs,book,code,rule,feature,learner,params,level,fixed):
    @lru_cache(None)
    def request(t,a):
        return paid(jobs[t],a,book[t][3][a],book[t][2][a],code,rule)
    def sense(t,a,index):
        if index is None:
            return book[t][3][a],book[t][2][a]
        return read(request(t,a),index)
    rows,notes = {},{}
    for style in CAPS:
        fn,args = make(style,feature,learner,params,level,fixed if style=="memo" else None)
        result = fn(*args,sense,lambda a:book[-1][2][a])
        row,note,trail,last = result
        require(replay(fn,args,trail,last)==result,"access drift")
        if style=="learned":
            note["witness"] = [list(r) for r in trail]
            note["last"] = last
        rows[style],notes[style] = row,note
    if not notes["learned"]["expanded"]:
        require(rows["testonly"]==rows["learned"] and
                notes["testonly"]["trace"]==notes["learned"]["trace"],"retention")
    request.cache_clear()
    return dict(rows=rows,notes=notes)
