"""Individual paid receipt replay for every decision rule and controller ablation.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from types import FunctionType
from source60 import require
from buyer59 import controller as previous
from ask59 import contest
from buyer60 import controller as last
from buyer61 import controller
import meter52 as parent

CAPS = dict(active=640,rollback=640,anytime=640,reader59=640,analytic=640,flat=640,quiet=640,
            split=640,ask=640,all=640,stale=640,single=640,strict=640,short=256,short_parent=256)


def meter(config):
    packed,old,k,calendar,inst,spec,policy,plan,relation,*prior_config = config
    delay = plan[0]
    rule = contest(k)
    new = packed>>12
    def learn(mode="active",timing=old,test=new,code=packed):
        return controller(delay,calendar,rule,(code,timing,test),mode,CAPS[mode])
    arms = dict(active=learn(),rollback=last(delay,calendar,rule,old),
                anytime=last(delay,calendar,rule,0),reader59=previous(delay,calendar,rule),
                analytic=learn("analytic"),flat=learn(timing=0),quiet=learn(test=0),
                split=learn(test=10),ask=learn(test=8),all=learn(test=15),
                stale=learn(code=0,test=0),single=learn("single"),strict=learn("strict"),
                short=learn("short"),short_parent=last(delay,calendar,rule,old,"short"))
    design = {k:(buyer,"learn","short" if CAPS[k]==256 else "learned",CAPS[k])
              for k,buyer in arms.items()}
    require(set(design)==set(CAPS),"missing design")
    env = dict(parent.__dict__,ARMS=design)
    for fn in (parent.make,parent.annotate,parent.compare):
        env[fn.__name__] = FunctionType(fn.__code__,env)
    def compare(jobs,book,code,rule):
        item = env["compare"](jobs,book,code,rule,prior_config,tuple(CAPS))
        hints = item["notes"]
        rows = item["rows"]
        require(rows["analytic"][:2]==rows["active"][:2] and
                hints["analytic"]["trace"]==hints["active"]["trace"],"algebraic rival")
        if "experiment" not in hints["active"]:
            require(rows["active"][:2]==rows["rollback"][:2] and
                    hints["active"]["trace"]==hints["rollback"]["trace"],"inherited opening")
        return item
    return compare
