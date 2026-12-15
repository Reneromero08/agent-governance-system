"""Run the inherited actuator on a new ranking, never supplying an answer.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run46.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, test forgetting using the worlds an incomplete rule can generate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from link46 import masked_replay, transform, require, checksum
from trial45 import TAIL, vote
from fork45 import inquire, table
from synthesize45 import act
from rivals46 import select

WINDOW = 4096
SEED = 416
MAX_PAID = 640


def measure(book,base,memory,terms,ranking):
    require(len(book)==WINDOW,"wide calendar")
    bill,trail,_ = masked_replay(book[:SEED],base[-1])
    edits = base[1][0][1:]
    def sign(a,s,f):
        return transform((vote(a,s),(a,1024+s,2048+f)),edits)
    chosen,price,selection = select([sign(*r) for r in trail],memory,ranking)
    span = WINDOW-SEED-1
    visits = Counter()
    calls = []
    def observe(t,action):
        q,j = divmod(t,len(chosen["cycle"]))
        require(action==16+visits[j]%2 and 0<=t<span and
                (not calls or calls[-1][0]<SEED+t),"out of order")
        a = act(terms,chosen["p"],q,visits[j])
        visits[j] += 1
        _,_,cost,site = book[SEED+t]
        calls.append((SEED+t,a,site[a],cost[a]))
        return sign(a,site[a],cost[a])
    state,receipt = inquire(chosen,span,MAX_PAID-SEED-1,TAIL,"separate",observe)
    arms = [trail[-1][0]]+[a for t,a,s,f in calls]
    a = arms[-1]
    last = book[-1][2][a]
    spent = len(trail)+len(calls)+1
    require(spent<=MAX_PAID,"too many purchases")
    bill += sum(r[3] for r in calls)+last+sum(a!=b for a,b in zip(arms,arms[1:]))+len(arms)
    bill += price+receipt["work"]+span+(1+len(edits))*(spent-1)+(5+2*len(terms))*len(calls)
    pred = table(state,span)
    meta = dict(trace=checksum([trail,calls,a,last]),selection=selection,receipt=receipt,
                width=len(chosen["cycle"]) if chosen else 0,phase=chosen["p"] if chosen else 0,
                recall=price)
    return [pred,spent,bill,int(bool(pred))],meta,trail,calls,a


def verify(book,base,memory,terms,ranking):
    result,details,trail,calls,arm = measure(book,base,memory,terms,ranking)
    sparse = [None]*WINDOW
    for t,(a,s,f) in enumerate(trail):
        sparse[t] = (None,None,{a:f},{a:s})
    for t,a,s,f in calls:
        sparse[t] = (None,None,{a:f},{a:s})
    sparse[-1] = (None,None,{arm:book[-1][2][arm]},None)
    require(measure(sparse,base,memory,terms,ranking)[:2]==(result,details),"unpaid evidence")
    return result,details
