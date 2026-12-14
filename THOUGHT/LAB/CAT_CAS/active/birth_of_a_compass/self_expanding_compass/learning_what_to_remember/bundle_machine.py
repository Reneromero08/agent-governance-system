"""Mount the inherited replacement test on two banks of selected response wires.

FRAME: bridge
CONSTRUCTION INPUTS: archived replacement rule, response groupings and public development interventions
VERIFICATION INPUTS: fixture pairs, sealed physical interventions and all contributing alternatives
CARRIER: catalytic_tape
REPRO: python -B run_bundles.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use an old replacement rule to construct a higher-order sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated switch banks and anonymous functional relations
"""
from itertools import product
from evidence import check,ident,accepts
from guards import clauses,requests
from meter import meter


def wiring(reader):
    # The old guarantee drops the second role from a successful diagonal.
    prior,guards = reader[-2:]
    picks = [(f,g) for (f,v),g in zip(clauses(prior),guards[:-1],strict=True)
             if f[0]==f[1] and f[0]==f[2] and f[1]!=f[3] and v]
    check(len(picks)==1,'No inherited removal operation')
    form,guard = picks[0]
    pair, = requests(form,guard)
    check(all(index==0 for _,index in pair),'Unexpected condition')
    return reader[-4],tuple(role for role,_ in pair)


def inputs(n,depth,selected,word):
    fields = (sorted(selected),sorted(set(range(n))-set(selected)),
              list(range(n,n+depth)),[n+depth])
    return tuple(x for i,part in enumerate(fields) if word>>i&1 for x in part)


def materialize(columns,ids):
    check(bool(ids),'Empty group')
    return list(zip(*(columns[j] for j in ids),strict=True))


def observe(channels,cols):
    veto,roles = channels
    first,second = (materialize(cols,item) for item in roles)
    # Use the learned two-event veto. For the large panels the exact same
    # equality/difference test can be indexed by the equality field.
    if len(first)<48 or veto!=[7,8]:
        return int(accepts(veto,second,[(s,) for s in first]))
    groups = {}
    for report,want in zip(first,second,strict=True):
        if groups.setdefault(report,want)!=want:
            return 0
    return 1


def connect(n,depth,selected,program,wire):
    veto,order = wire
    slots = [inputs(n,depth,selected,word) for word in program]
    return veto,tuple(slots[i] for i in order)


def terminal(rig,wire,cap,seed):
    records = []
    def evaluate(i,j):
        check(i==len(records)-1 and j==0,'Bad address')
        return observe(records[i],rig.columns)
    ask,receipt = meter(cap,seed,cap,evaluate)
    def query(selected,program):
        channels = connect(rig.n,rig.depth,selected,program,wire)
        check(len(records)<cap and channels not in records,'Repeated query or overspend')
        records.append(channels)
        return ask(len(records)-1,0)
    def bill():
        audit = receipt()
        check(len(records)==audit['issued'],'Bad receipt')
        return dict(tape=audit,channel=ident(records),fixtures=len(rig.rows),
                    cells=len(rig.rows)*sum(len(slot) for _,slots in records for slot in slots))
    return query,bill
