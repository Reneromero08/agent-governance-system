"""Audit every acquired sign, the acquisition bill and a rival that can delay a decision.

FRAME: bridge
CONSTRUCTION INPUTS: paid receipts, earlier clocks and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run52.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn new readings from earlier failures and buy only consequential signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from lesson52 import require,WINDOW,HORIZON,checksum,vote,transform
from verify50 import scalar


def inspect(entry,feature,learner,rules,params):
    note = entry["notes"]["active"]
    table,n,bill,installed = entry["rows"]["active"]
    trail,last = note["witness"],note["last"]
    require(n==len(trail)+1 and checksum([trail,last])==note["trace"],"changed receipts")
    atoms = [*learner[0],*rules]
    edits = params[0][1][0][1:]
    price = sum(r[3] for r in trail)+last+sum(note["work"].values())
    price += len(trail)*(2+len(edits)+3*len(atoms))
    price += sum(a[1]!=b[1] for a,b in zip(trail,trail[1:]))
    require(price==bill and installed==int(bool(table)),"wrong charge")
    data,extra,raw = [],[],[]
    prev = -1
    for t,a,s,f,ask,v,k in trail:
        require(prev<t<WINDOW-1 and a in (16,17),"access")
        prev = t
        x = transform((vote(a,s),(a,1024+s,2048+f)),edits)
        for i,(site,fee,mult) in enumerate(atoms):
            if not x and (site,fee)==(s,f):
                x = mult*(2*a-33)
                if i>=len(learner[0]):
                    raw.append([t,x,s,f])
        require(ask==int(not x) and k==2*ask and (not v or ask),"comparison")
        if v:
            x = feature[2]*v
            extra.append([t,x])
        if x:
            data.append((t,x))
    require(note["new"]==extra and note["fired"]==raw and len(data)==note["nonblank"],"sign log")
    if table:
        require(note["used"]-note["early"]==32,"incomplete audit")
    return data


def lift(events,d,p,forecast):
    """Split even and odd blocks, with a single contrary target cell if possible."""
    base = scalar(events,d,p)
    require(base is not None,"inconsistent")
    first = [base.get(i,1) for i in range(d)]
    wide = first+[v*p for v in first]
    require(all(wide[t%(2*d)]==x for t,x in events),"lift violates evidence")
    required = range(WINDOW,WINDOW+HORIZON)
    require(all(t%d in base for t in required) and
            [wide[t%(2*d)] for t in required]==forecast,"unforced horizon")
    covered = {t%(2*d) for t,x in events}
    free = sorted({t%(2*d) for t in required}-covered)
    if not free or 2*d>639:
        return None
    j = free[0]
    other = wide.copy()
    other[j] *= -1
    require(all(other[t%(2*d)]==x for t,x in events),"wrong witness")
    differences = [t for t in required if other[t%(2*d)]!=wide[t%(2*d)]]
    require(differences,"no disagreement")
    return dict(cell=j,free=len(free),changes=differences,covered=len(covered))
