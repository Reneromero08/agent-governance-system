"""Fresh receipts per arm. All policies are replayed with only those receipts.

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
from source53 import require
from buyer53 import active,grow,passive
import meter52 as parent

CAPS = dict(active=640,rollback=640,screen=640,false_phase=640,hand=640,
            double=640,triple=640,five=640,broad=640,short=256,short_parent=256)


def meter(config):
    relation,*prior = config
    a,b,p,q = relation
    use = grow(relation)
    arms = dict(active=use,rollback=active,screen=passive(relation),
                false_phase=grow((a,b,-p,(-p)**a)),hand=grow((2,1,1,1),simple=True),
                double=grow(manual=2,simple=True),triple=grow(manual=3,simple=True),
                five=grow(manual=5,simple=True),short=use,short_parent=active)
    design = {k:(buyer,"learn","short" if CAPS[k]==256 else "learned",CAPS[k])
              for k,buyer in arms.items()}
    design["broad"] = parent.ARMS["broad_sensor"]
    require(set(CAPS)==set(design),"missing control")
    env = dict(parent.__dict__,ARMS=design)
    for fn in (parent.make,parent.annotate,parent.compare):
        env[fn.__name__] = FunctionType(fn.__code__,env)
    def compare(jobs,book,code,rule):
        item = env["compare"](jobs,book,code,rule,prior,tuple(CAPS))
        rows,notes = item["rows"],item["notes"]
        require(notes["screen"]["trace"]==notes["rollback"]["trace"] and
            (not rows["screen"][0] or rows["rollback"][0]==rows["screen"][0]),"changed readings")
        if not notes["active"]["promoted"]:
            require(notes["active"]["trace"]==notes["rollback"]["trace"] and
                    rows["active"]==rows["rollback"],"unrequested change")
        return item
    return compare
