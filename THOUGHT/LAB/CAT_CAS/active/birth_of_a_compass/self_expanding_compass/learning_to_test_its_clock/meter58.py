"""Replay every causal action without the simulator. Share no receipts between buyers.

FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor and opening, synthetic signs and erasures, current paid evidence
VERIFICATION INPUTS: fresh solver schedules, target signs and competing buyers
CARRIER: catalytic_tape
REPRO: python -B run58.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an experiment to question the coordinate system itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded signed returns on finite balanced rows
"""
from types import FunctionType
from collections import Counter
from source58 import require,WINDOW
from buyer57 import controller as previous
from buyer58 import controller,AUDIT
from returns58 import search,Return
from calendar58 import START,REGULAR,UNIFORM
from buyer56 import controller as prior
import meter52 as parent

CAPS = dict(active=640,rollback=640,extra=640,unbound=640,retro=640,guard=640,
            contiguous=640,regular=640,random=640,stride=640,direct=640,
            keep=640,weak=640,once=640,reverse=640,validate=640,
            r52=640,short=256,short_parent=256)


def reread(parent,finish):
    def run(program,terms,observe,cap,level,style,fixed):
        events = []
        def record(t,arm):
            x = observe(t,arm)
            if x:
                events.append((t,x))
            return x
        _,note = parent(program,terms,record,cap,level,style,fixed)
        used = note["used"]
        work = Counter(note["work"])
        work["retro"] += used
        if finish:
            for t in range(AUDIT+used-note["early"],WINDOW-1):
                record(t,16+(t&1))
                work["finish"] += 3
                used += 1
        fits = search(events,work,level)
        forecasts = []
        for triple in fits:
            if triple[0]!=fits[0][0]:
                break
            forecasts.append(Return(events,triple,work).output())
        work["agree"] += len(forecasts)*128
        out = None
        if used-note["early"]==32 and forecasts and all(q==forecasts[0] for q in forecasts):
            out = forecasts[0]
        require(used<cap,"wrong budget")
        return out,dict(note,used=used,nonblank=len(events),live=len(fits),work=dict(work))
    return run


def meter(config):
    calendar,inst,spec,policy,plan,relation,*prior_config = config
    delay,share,ms,joint = plan
    def make(pairs):
        return prior(delay,share,ms,policy,tuple(pairs))
    def learn(mode="full",x=calendar):
        return controller(delay,x,mode)
    use = learn()
    backup = previous(delay,share,ms,policy,inst)
    arms = dict(active=use,rollback=backup,extra=make((m,k+1) for m,k in spec),
                unbound=make((m,639) for m,k in spec),
                retro=reread(backup,False),guard=reread(backup,True),
                contiguous=learn(x=START),regular=learn(x=REGULAR),random=learn(x=UNIFORM),
                stride=learn("stride"),direct=learn("direct"),keep=learn("keep"),
                weak=learn("weak"),once=learn("once"),reverse=learn("reverse"),
                validate=learn("validate"),short=use,short_parent=backup)
    design = {k:(buyer,"learn","short" if CAPS[k]==256 else "learned",CAPS[k])
              for k,buyer in arms.items()}
    design["r52"] = parent.ARMS["active"]
    require(set(design)==set(CAPS),"missing design")
    env = dict(parent.__dict__,ARMS=design)
    for fn in (parent.make,parent.annotate,parent.compare):
        env[fn.__name__] = FunctionType(fn.__code__,env)
    def compare(jobs,book,code,rule):
        item = env["compare"](jobs,book,code,rule,prior_config,tuple(CAPS))
        hints = item["notes"]
        rows = item["rows"]
        require(hints["retro"]["trace"]==hints["rollback"]["trace"],"retroactive change")
        require(hints["validate"]["trace"]==hints["active"]["trace"],"different trial")
        if not hints["active"]["expanded"]:
            require(rows["active"]==rows["rollback"] and hints["active"]["trace"]==
                    hints["rollback"]["trace"],"inherited phase")
        return item
    return compare
