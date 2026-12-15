"""Replay every causal action without the simulator. Share no receipts between buyers.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run57.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate independent tests of inherited limits and invent a new neural readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from types import FunctionType
from source57 import require
from buyer55 import controller as old
from buyer56 import controller as prior
from buyer57 import controller
from buyer54 import controller as r54
import meter52 as parent

CAPS = dict(active=640,rollback=640,old=640,extra=640,unbound=640,free=640,
            clean=640,round1=640,shortest=640,no_confirm=640,early=640,
            r54=640,broad=640,r52=640,short=256,short_parent=256)


def meter(config):
    inst,spec,policy,plan,relation,*prior_config = config
    delay,share,ms,joint = plan
    def make(pairs):
        return prior(delay,share,ms,policy,tuple(pairs))
    def learn(ins,mode="mix"):
        return controller(delay,share,ms,policy,ins,mode)
    use = learn(inst)
    backup = make(spec)
    arms = dict(active=use,rollback=backup,old=old(delay,share,ms,policy),
                extra=make((m,k+1) for m,k in spec),
                unbound=make((m,639) for m,k in spec),
                free=make((m,639) for m in range(2,12)),
                clean=learn((0,1,1,1)),round1=learn((1,2,1,0)),shortest=learn((0,0,1,0)),
                no_confirm=learn((inst[0],inst[1],0,inst[3])),early=learn(inst,"early"),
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
        item = env["compare"](jobs,book,code,rule,prior_config,tuple(CAPS))
        hints = item["notes"]
        rows = item["rows"]
        if not hints["active"]["transitions"]:
            require(hints["active"]["trace"]==hints["rollback"]["trace"] and
                    rows["active"][:2]==rows["rollback"][:2],"no challenge")
        return item
    return compare
