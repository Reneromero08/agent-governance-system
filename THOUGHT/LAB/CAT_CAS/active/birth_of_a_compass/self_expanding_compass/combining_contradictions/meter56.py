"""Replay every causal action without the simulator. Share no receipts between buyers.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run56.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how contradictions combine and use them to challenge a confident forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from types import FunctionType
from source56 import require
from buyer55 import controller as old
from buyer56 import controller
from buyer54 import controller as r54
import meter52 as parent

CAPS = dict(active=640,rollback=640,linked=640,late=640,early=640,one=640,
            previous=640,extra=640,unbound=640,all_periods=640,
            r54=640,broad=640,r52=640,short=256,short_parent=256)


def meter(config):
    spec,policy,plan,relation,*prior = config
    delay,share,ms,joint = plan
    def make(pairs,mode="mix"):
        return controller(delay,share,ms,policy,tuple(pairs),mode)
    use = make(spec)
    backup = old(delay,share,ms,policy)
    arms = dict(active=use,rollback=backup,linked=make((m,1) for m in ms),
                late=make(spec,"late"),early=make(spec,"early"),
                one=make((m,1) for m,k in spec),
                previous=make((m,k) for m,k in spec if m in ms),
                extra=make((m,k+1) for m,k in spec),
                unbound=make((m,639) for m,k in spec),
                all_periods=make((m,max(k for _,k in spec)) for m in range(2,12)),
                r54=r54(delay,share,ms),short=use,short_parent=backup)
    design = {k:(buyer,"learn","short" if CAPS[k]==256 else "learned",CAPS[k])
              for k,buyer in arms.items()}
    design["broad"] = parent.ARMS["broad_sensor"]
    design["r52"] = parent.ARMS["active"]
    require(set(design)==set(CAPS),"missing design")
    env = dict(parent.__dict__,ARMS=design)
    for fn in (parent.make,parent.annotate,parent.compare):
        env[fn.__name__] = FunctionType(fn.__code__,env)
    def compare(jobs,book,code,rule):
        item = env["compare"](jobs,book,code,rule,prior,tuple(CAPS))
        hints = item["notes"]
        rows = item["rows"]
        require(hints["late"]["trace"]==hints["rollback"]["trace"],"late search drift")
        if not hints["active"]["transitions"]:
            require(hints["active"]["trace"]==hints["rollback"]["trace"] and
                    rows["active"][:2]==rows["rollback"][:2],"no challenge")
        return item
    return compare
