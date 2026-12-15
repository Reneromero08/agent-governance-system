"""Replay every causal action without the simulator. Share no receipts between buyers.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid chronologies, reassembled words, erasures and synthetic interventions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run54.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how to schedule measurements before committing to a law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from types import FunctionType
from source54 import require
from buyer54 import controller,timed
from buyer53 import grow
import meter52 as parent

CAPS = dict(active=640,rollback=640,r52=640,late_start=640,zero_start=640,shift_only=640,
            prior_only=640,exact=640,joint=640,wait=640,broad=640,short=256,short_parent=256)


def meter(config):
    plan,relation,*prior = config
    delay,share,ms,joint = plan
    nested = grow(relation)
    use = controller(delay,share,ms)
    arms = dict(active=use,rollback=nested,late_start=controller(2048,share,ms),
                zero_start=controller(0,share,ms),shift_only=timed(nested,delay),
                prior_only=controller(delay,share,(relation[0],)),exact=controller(delay,share,()),
                joint=controller(delay,share,joint),wait=controller(delay,2,ms),
                short=use,short_parent=nested)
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
        if not hints["active"]["expanded"]:
            require(all(hints[k]["trace"]==hints["active"]["trace"] for k in
                    ("shift_only","prior_only","exact","joint","wait","short")),"opening drift")
        return item
    return compare
