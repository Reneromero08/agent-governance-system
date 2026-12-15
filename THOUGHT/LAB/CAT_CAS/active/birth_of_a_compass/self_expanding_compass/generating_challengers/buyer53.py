"""Compile a learned nesting into a measurement rule, leaving the old opening alone.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid signs, self-imposed erasures and counterfactuals
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run53.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a rival law from a masked explanation and buy a separating measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from types import FunctionType
from source53 import require,WINDOW,HORIZON
from target52 import active,arithmetic
from grow50 import fold


def grow(relation=None,manual=None,simple=False):
    """A compatible enlarged clock includes every filling of its signed parent."""
    engine = arithmetic if simple else active
    previous = engine.__globals__["fold"]
    if relation:
        a,b,p0,q = relation
        require(a>1 and b==1 and p0**a==q,"unsupported nesting")
    else:
        require(type(manual) is int and manual>=2,"unsupported manual rule")

    def propose(events,d,p,work):
        work["compile"] += 5
        m = a if relation and p==p0 else (1 if relation else manual)
        if 1<m and d*m<=639:
            d,p = d*m,p**m
            work["nested"] += 1
        return previous(events,d,p,work)

    return FunctionType(engine.__code__,dict(engine.__globals__,fold=propose))


def passive(relation):
    """Same measurements as the parent. Veto releases not forced under the challenger."""
    a,b,p0,q = relation
    require(a>1 and b==1 and p0**a==q,"unsupported nesting")
    def controller(program,terms,observe,cap,level,style,fixed):
        events = []
        def save(t,arm):
            x = observe(t,arm)
            if x:
                events.append((t,x))
            return x
        pred,info = active(program,terms,save,cap,level,style,fixed)
        w = info["work"]
        w["copy"] = 1+len(events)
        if pred and info["promoted"]:
            _,d,p,_,_ = info["promoted"][-1]
            w["compile"] = 5
            if p==p0 and d*a<=639:
                from collections import Counter
                work = Counter(w)
                law = fold(events,d*a,q,work)
                work["screen"] += 3*HORIZON
                if any(not law["cycle"][t%(d*a)] for t in range(WINDOW,WINDOW+HORIZON)):
                    pred = None
                info["work"] = dict(work)
        return pred,info
    return controller
