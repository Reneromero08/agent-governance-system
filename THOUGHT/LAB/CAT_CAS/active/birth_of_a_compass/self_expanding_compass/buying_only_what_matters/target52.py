"""The original buyer can still challenge consensus. Only its expanded search changes.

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
from types import FunctionType
from lesson52 import require,WINDOW,HORIZON
from identify51 import missing,apply
from archive51 import graph
from twins52 import extrema
from rivals47 import project
import grow50 as parent


def focus(analytic=False):
    """Keep the inherited challenge function untouched in its own module."""
    def fold(events,d,p,work):
        r = parent.fold(events,d,p,work)
        if analytic:
            model = tuple((1+t%d)*p**(t//d%2) for t in range(WINDOW,WINDOW+HORIZON))
            work["formula"] += 5*HORIZON
        else:
            # graph records one counter per query and four per projected value.
            model = graph(d,p,work)
        r["model"] = model
        r["need"] = missing(model,r["cycle"])
        work["index"] += 3*HORIZON
        work["initial_need"] += len(r["need"])
        return r

    def query(laws,t,work):
        split,r,y = parent.query(laws,t,work)
        if split and t<WINDOW-1-parent.GUARD:
            work["test"] += 2
            if t%len(r["cycle"]) not in r["need"]:
                work["bypass"] += 1
                return False,r,0
        return split,r,y

    def update(laws,t,x,work):
        live = parent.update(laws,t,x,work)
        if live:
            r, = live
            r["need"].discard(t%len(r["cycle"]))
            work["resolve"] += 2
        return live

    def agree(laws,span,work):
        require(span==WINDOW-1,"clock origin")
        if not laws:
            return None
        r, = laws
        work["ready"] += 1
        if r["need"]:
            return None
        if "readout" not in r:
            def send(x):
                trial = dict(p=r["p"],cycle=x)
                return tuple(project(trial,t) for t in range(WINDOW,WINDOW+HORIZON))
            # Recompute the horizon with opposite fills before release.
            values,unresolved = extrema(r["cycle"],send)
            require(not unresolved and values==apply(r["model"],r["cycle"]),"uncertain horizon")
            work["extrema"] += 3*len(r["cycle"])+14*HORIZON
            work["synthetic"] += 2
            # The grader ignores index zero. This is only a one-horizon answer.
            r["readout"] = [1,[1,*values]]
        return r["readout"]

    return FunctionType(parent.extend.__code__,dict(parent.extend.__globals__,fold=fold,
                        query=query,update=update,agree=agree))


active = focus()
arithmetic = focus(True)
