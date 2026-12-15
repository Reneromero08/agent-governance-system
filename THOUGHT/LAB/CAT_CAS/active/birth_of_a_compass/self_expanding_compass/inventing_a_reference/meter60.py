"""Individual paid receipt replay for every decision rule and controller ablation.

FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
"""
from types import FunctionType
from source60 import require
from buyer59 import controller as previous
from ask59 import contest
from buyer60 import controller
import meter52 as parent

CAPS = dict(active=640,rollback=640,flat=640,all_dates=640,uniform=640,early=640,
            late=640,block=640,dry=640,reverse=640,stop=640,mirror=640,stale=640,
            direct=640,short=256,short_parent=256)


def meter(config):
    code,k,calendar,inst,spec,policy,plan,relation,*prior_config = config
    delay = plan[0]
    rule = contest(k)
    reflected = sum(((code>>(4*j))&15)<<(4*(7-j)) for j in range(8))
    def learn(mode="learned",override=code):
        return controller(delay,calendar,rule,override,mode)
    arms = dict(active=learn(),rollback=previous(delay,calendar,rule),
                flat=learn(override=0x33333333),all_dates=learn(override=0),
                uniform=learn("uniform"),early=learn("early"),late=learn("late"),
                block=learn("block"),dry=learn("dry"),reverse=learn("reverse"),
                stop=learn("stop"),mirror=learn(override=reflected),
                stale=learn(override=0x44444444),direct=learn("direct"),
                short=learn("short"),short_parent=previous(delay,calendar,rule))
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
        if "reference" not in hints["active"]:
            require(rows["active"][:2]==rows["rollback"][:2] and
                    hints["active"]["trace"]==hints["rollback"]["trace"],"inherited policy")
        return item
    return compare
