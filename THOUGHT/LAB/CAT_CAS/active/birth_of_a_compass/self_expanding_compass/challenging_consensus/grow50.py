"""Extend a failed family before the final audit, using only the paid prefix.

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
from collections import Counter
from blind50 import require,WINDOW,LIMIT
from buyer48 import agree,opening,STARTS
from rivals47 import update,query,act
from distances50 import Spacings,fold

GUARD = 32
OLD_CAP = 256


def challenge(program,terms,observe,level):
    """Original opening. Once settled, actively question filled cells while time remains."""
    threshold,delay,tail,masks = program
    require(tail==GUARD,"audit length")
    skip = STARTS[delay]
    span = WINDOW-1-skip
    family = [dict(p=p,cycle=[0]*d,holes=d) for d in range(1,LIMIT+1) for p in (1,-1)]
    work = Counter(timer=WINDOW-1,init=2*sum(range(1,LIMIT+1))+4*LIMIT)
    visits = Counter()
    evidence = []
    early = ordinal = confirmations = tests = 0
    settled = False
    for audit in (False,True):
        ticks = range(span-tail,span) if audit else range(span-tail)
        for t in ticks:
            if not family or (not audit and (early>=OLD_CAP-tail-1 or confirmations>=level)):
                break
            split,r,y = query(family,t,work)
            if not audit and not split and not settled:
                continue
            d = len(r["cycle"])
            q,j = divmod(t,d)
            key = (d,r["p"],j)
            if not split:
                arm = 16+int(y<0)
                work["audit"] += 3
            elif len(family)>threshold:
                arm = opening(ordinal,masks)
                work["circuit"] += 2*len(masks)+1
                ordinal += 1
            else:
                arm = act(terms,r["p"],q,visits[key])
                work["action"] += 5+2*len(terms)
            visits[key] += 1
            work["lookup"] += 4
            x = observe(skip+t,arm)
            evidence.append((skip+t,x))
            early += int(not audit)
            if not audit and settled:
                tests += 1
                confirmations += int(bool(x))
                work["challenge"] += 3
            if x:
                family = update(family,t,x,work)
                if not audit and family and not settled:
                    settled = bool(agree(family,span,work))
    pred = agree(family,span,work)
    return pred,dict(used=len(evidence),early=early,opening=ordinal,
        nonblank=sum(bool(x) for t,x in evidence),live=len(family),
        remaining=sum(r["holes"] for r in family),work=dict(work),
        challenges=tests,confirmed=confirmations),evidence


def extend(program,terms,observe,cap,level,style,fixed):
    prediction,base,evidence = challenge(program,terms,observe,level)
    if base["live"] or base["used"]!=base["early"] or style=="testonly":
        return prediction,dict(base,expanded=False,promoted=[])
    require(not prediction and program[2]==GUARD,"invalid growth point")
    if style=="eager":
        level = max(1,level//2)
    elif style=="cautious":
        level *= 2
    work = Counter(base["work"])
    work["transfer"] += len(evidence)
    events = [(t,x) for t,x in evidence if x]
    visits = Counter()
    promotions = []
    family = []
    stream = None
    if style in ("memo","double","broad"):
        if style=="memo":
            pairs = [fixed]
        else:
            high = (2 if style=="double" else 4)*LIMIT
            pairs = [(d,p) for d in range(LIMIT+1,high+1) for p in (1,-1)]
        family = [dict(p=p,cycle=[0]*d,holes=d) for d,p in pairs]
        work["create"] += sum(d+2 for d,p in pairs)
        for t,x in events:
            family = update(family,t,x,work)
            if not family:
                break
    else:
        require(style in ("learned","eager","cautious","short"),"policy")
        stream = Spacings(LIMIT,cap-1)
        work["create"] += 2*(1+cap//64)
        for t,x in events:
            stream.add(t,x,work)
    used = early = base["used"]
    ordinal = base["opening"]
    changed = True
    stop = WINDOW-1
    masks = program[3]
    for audit in (False,True):
        ticks = (range(stop-GUARD,stop) if audit else range(evidence[-1][0]+1,stop-GUARD))
        for t in ticks:
            if not audit and early>=cap-GUARD-1:
                break
            if not family and stream and not audit and changed:
                proposal = stream.emerge(events,level,work)
                changed = False
                if proposal:
                    rank,neg_d,sign = proposal
                    promotions.append([t,-neg_d,sign,rank,len(events)])
                    family = [fold(events,-neg_d,sign,work)]
            if family:
                split,r,y = query(family,t,work)
                if not audit and not split:
                    if agree(family,stop,work):
                        break
                    continue
                d = len(r["cycle"])
                q,j = divmod(t,d)
                key = (d,r["p"],j)
                if not split:
                    arm = 16+int(y<0)
                    work["audit"] += 3
                elif len(family)>program[0]:
                    arm = opening(ordinal,masks)
                    ordinal += 1
                    work["circuit"] += 2*len(masks)+1
                else:
                    arm = act(terms,r["p"],q,visits[key])
                    work["action"] += 5+2*len(terms)
                visits[key] += 1
                work["lookup"] += 4
            elif not stream or audit:
                break
            else:
                arm = opening(ordinal,masks)
                ordinal += 1
                work["circuit"] += 2*len(masks)+1
            x = observe(t,arm)
            used += 1
            early += int(not audit)
            if x:
                events.append((t,x))
                if stream and not audit:
                    stream.add(t,x,work)
                    changed = True
                if family:
                    family = update(family,t,x,work)
                    if not audit and family and agree(family,stop,work):
                        break
    pred = agree(family,stop,work)
    require(used<cap and (not pred or used-early==GUARD),"missing final audit")
    return pred,dict(used=used,early=early,opening=ordinal,nonblank=len(events),live=len(family),
                     remaining=sum(r["holes"] for r in family),work=dict(work),
                     expanded=True,promoted=promotions,start=base["used"],
                     challenges=base["challenges"],confirmed=base["confirmed"])
