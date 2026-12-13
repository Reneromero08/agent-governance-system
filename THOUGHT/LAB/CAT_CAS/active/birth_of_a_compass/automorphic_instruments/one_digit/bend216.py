"""Compare the augmented panel using the same held-out fourth-zero rule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bend216.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band216 import SEALED, check, committed, finish, options, pins, require
import observe216
from observe216 import apply_queue, forecast194, guard200, reader208

SRC = ("bend216.py","jump216.py","jump.json",*observe216.SRC)


def augmented(name):
    if name=="predictions.json":
        return apply_queue(observe216.primary(name),check("jump.json"))
    if name in ("matches.json","fourths.json"):
        return check("jump_"+name)
    return check(name)


def run(args):
    committed(*SEALED,"jump","waves")
    if args.stage=="fourth":
        committed("jump_matches")
    def save(name,src,write,**payload):
        require(name in ("matches.json","fourths.json"),"Unknown stage")
        finish("jump_"+name,src,write,**payload)
    def sources(*ns):
        return pins(*SRC,*("jump_"+n if n=="matches.json" else n for n in ns))
    mod = forecast194 if args.stage=="match" else guard200
    with patch.multiple(mod,ARMS=("fixed",),LINKS=reader208.LINKS,check=augmented,finish=save,pins=sources):
        getattr(mod,args.stage)(args.write)


if __name__=="__main__":
    run(options(__doc__,("match","fourth")))
