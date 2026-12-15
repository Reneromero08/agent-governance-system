"""Replay every causal action without the simulator. Share no receipts between buyers.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
from types import FunctionType
from source59 import require
from buyer57 import controller as previous
from buyer58 import controller as baseline
from buyer59 import controller
from ask59 import contest
from calendar58 import UNIFORM
from buyer56 import controller as prior
from meter58 import reread
import meter52 as parent

CAPS = dict(active=640,rollback=640,r57=640,unbound=640,guard=640,random=640,
            hand=640,cross=640,one=640,shuffled=640,top=640,floor=640,once=640,frozen=640,
            bare=640,rotate=640,reverse=640,off=640,both=640,
            short=256,short_parent=256)


def meter(config):
    k,calendar,inst,spec,policy,plan,relation,*prior_config = config
    delay,share,ms,_ = plan
    rule = contest(k)
    shuffled = tuple(tuple((1-x,y) if y==2 else (x,y) for x,y in clause) for clause in rule)
    def learn(mode="full",x=calendar,formula=rule):
        return controller(delay,x,formula,mode)
    use = learn()
    backup = baseline(delay,calendar)
    other = previous(delay,share,ms,policy,inst)
    arms = dict(active=use,rollback=backup,r57=other,
                unbound=prior(delay,share,ms,policy,tuple((m,639) for m,_ in spec)),
                guard=reread(other,True),random=baseline(delay,UNIFORM),
                hand=learn(formula=None),one=learn("one"),
                cross=learn(formula=(((0,2),(1,3)),((1,2),(0,3)))),
                shuffled=learn("scramble",formula=shuffled),
                top=learn("top"),floor=learn("floor"),once=learn("once"),
                frozen=learn("frozen"),bare=learn("bare"),rotate=learn("rotate"),
                reverse=learn("reverse"),off=learn(formula=()),both=learn(x=UNIFORM),
                short=use,short_parent=backup)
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
        for rival,anchor in (("hand","active"),("off","rollback")):
            require(rows[rival][:2]==rows[anchor][:2] and
                    hints[rival]["trace"]==hints[anchor]["trace"],"semantic control")
        if not hints["active"]["expanded"]:
            require(rows["active"]==rows["rollback"] and hints["active"]["trace"]==
                    hints["rollback"]["trace"],"inherited phase")
        return item
    return compare
