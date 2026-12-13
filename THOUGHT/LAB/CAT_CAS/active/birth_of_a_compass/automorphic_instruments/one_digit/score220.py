"""Reapply the original scoring code, including every failed fit, after the replies are committed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh score220.py grade --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band220 import SEALED, committed, options, require, translated
from failures220 import budget
import evaluate218
import grade218
import judge218
import policy216
import questions218
import reach218
import strategy218
import verify218

DECISIONS = ("decisions_proposal","decisions_high","stress_decisions_proposal","stress_decisions_high")
SRC = ("score220.py","failures220.py","FAILURES220.md",*(k+".json" for k in DECISIONS))
STAGES = dict(grade=grade218,judge=judge218,verify=verify218,evaluate=evaluate218,questions=questions218)


def run(args):
    committed(*SEALED,*DECISIONS,"direct","weights","fold")
    mod = STAGES[args.stage]
    with translated(grade218,strategy218,judge218,reach218,evaluate218,questions218,verify218), \
            patch.object(policy216,"budget",budget),patch.object(mod,"SRC",(*mod.SRC,*SRC)):
        if mod is evaluate218:
            # The method was exploratory at 218. These calls were committed
            # here before the comparisons. This does not change any verdict.
            store = mod.finish
            def save(k,src,write,**values):
                values["scope"] = ("All emissions including diagnostic failures. See FAILURES220.md. "
                                   "Only eligible packets with valid radii earn conditional credit. "
                                   "The frozen interventions were prospective. Raw totals include invalid fits. "
                                   "Python builds the enclosures. Lean checks laws and supplied comparisons.")
                store(k,src,write,**values)
            with patch.object(mod,"finish",save):
                mod.run(args.write)
        else:
            mod.run(args.write)


if __name__=="__main__":
    run(options(__doc__,tuple(STAGES)))
