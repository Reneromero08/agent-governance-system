"""Maintain all possible completions without instantiating every sign assignment.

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
from pathlib import Path
import sys

sys.path.insert(1,str(Path(__file__).resolve().parents[1]/"generating_counterexamples"))
from rivals46 import packet, read, project, cost, check, select
from synthesize45 import act

SIZE = 416
SPAN = 4096-SIZE-1
TAIL = 64
CAP = 640-SIZE-TAIL-1
HORIZON = 128
LIMIT = 56


def decode(plan):
    check(len(plan)==3 and all(type(x)==int for x in plan))
    span,cut,watch = plan
    check(span in (0,1) and 0<=cut<=3 and watch in (0,1))
    return tuple(plan)


def start_at(seed,cut):
    # Zero keeps all history. One is the selected parent's own cut.
    # The other choices keep four traversals of the maximum width.
    return (0,seed["start"],SIZE-4*LIMIT,
            SIZE-4*LIMIT if seed["start"] else 0)[cut]


def build(xs,seed,plan,style):
    """Construct the family at the end of the seed. All cells share this origin."""
    all_laws,cut,_ = decode(plan)
    if seed is None:
        return [],0,0
    pos = start_at(seed,cut)
    d,p = len(seed["cycle"]),seed["p"]
    if style=="double":
        pairs = [(2*d,1)] if 2*d<=LIMIT else [(d,p)]
    elif all_laws:
        pairs = [(n,s) for n in range(1,LIMIT+1) for s in (1,-1)]
    else:
        pairs = [(d,p)]
    bits = packet(xs[pos:])
    meter = Counter()
    laws = []
    for width,phase in pairs:
        meter["candidates"] += 1
        row = read(bits,width,phase,6,0,meter)
        if row is None:
            continue
        start,plus,minus,_ = row
        check(start==0)
        cells = [((plus>>i)&1)-((minus>>i)&1) for i in range(width)]
        meter["decode"] += width
        laws.append(dict(cycle=cells,p=phase,holes=cells.count(0)))
    return laws,cost(meter)+2*bits[0],pos


def forecast(laws,work):
    """Projection at the paid but never fed job and the 128 graded offsets."""
    if not laws:
        return None
    work["inspect"] += len(laws)
    if any(r["holes"] for r in laws):
        return None
    first = laws[0]
    result = [first["p"],[project(first,SPAN+i) for i in range(len(first["cycle"]))]]
    work["decode"] += len(first["cycle"])
    for r in laws[1:]:
        for t in range(SPAN+1,SPAN+1+HORIZON):
            work["compare"] += 2
            if project(r,t)!=project(first,t):
                return None
    return result


def update(laws,t,x,work):
    if not x:
        return laws
    keep = []
    for r in laws:
        q,j = divmod(t,len(r["cycle"]))
        y = x*r["p"] if q&1 else x
        a = r["cycle"][j]
        work["update"] += 3
        if not a:
            r["cycle"][j] = y
            r["holes"] -= 1
        if a in (0,y):
            keep.append(r)
    return keep


def query(laws,t,work):
    """A blank admits two completions. Opposing filled cells also separate worlds."""
    first = None
    for r in laws:
        y = project(r,t)
        work["probe"] += 1
        if y==0 or first is not None and y!=first:
            return True,r,0
        first = y
    return False,laws[0],first


def ask(laws,plan,terms,observe,style="target",calendar=None):
    """Only observe(t,a) accesses the world. A tick can be purchased once."""
    work = Counter()
    visits = Counter()
    n = len(laws)
    holes = sum(r["holes"] for r in laws)
    used = early = unknown = settled = 0
    final = None
    # A no-query certificate allows jumping directly to the compulsory audit.
    # On fixed calendars retain every scheduled purchase, including after agreement.
    fixed = calendar is not None
    if fixed:
        check(len(calendar)<=CAP and all(0<=x<SPAN-TAIL for x in calendar))
    if laws:
        final = forecast(laws,work)
    if n:
        for part in (0,1):
            ticks = range(SPAN-TAIL) if part==0 else range(SPAN-TAIL,SPAN)
            for t in ticks:
                if not part:
                    if (not fixed and (early>=CAP or final or not laws)):
                        break
                    if fixed and t not in calendar:
                        continue
                if laws:
                    split,r,y = query(laws,t,work)
                    if not fixed and not part and not split:
                        continue
                    q,j = divmod(t,len(r["cycle"]))
                    key = (len(r["cycle"]),r["p"],j)
                    a = act(terms,r["p"],q,visits[key])
                    visits[key] += 1
                    work["act"] += 5+2*len(terms)
                    if part and plan[2] and not split:
                        # One arm can expose a contradiction, the other cannot.
                        a = 16+int(y<0)
                    unknown += int(split)
                    settled += int(not split)
                elif fixed:
                    a = 16
                else:
                    break
                x = observe(t,a)
                check(x in (-1,0,1))
                used += 1
                early += int(not part)
                work["read"] += 4
                if x:
                    laws = update(laws,t,x,work)
                    if not laws or not final:
                        final = forecast(laws,work)
    final = forecast(laws,work)
    check(early<=CAP and used<=CAP+TAIL)
    return final,dict(initial=n,live=len(laws),holes=holes,early=early,used=used,
                      remaining=sum(r["holes"] for r in laws),split=unknown,
                      settled=settled,work=dict(work))
