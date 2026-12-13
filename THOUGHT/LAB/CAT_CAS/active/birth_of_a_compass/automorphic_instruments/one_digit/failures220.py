"""Keep failed correction premises as failures while recording the numerical diagnostics.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh failures220.py policy --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from unittest.mock import patch

import numpy as np

import band220
from band220 import options, require
import budget214 as base
import policy216
import strategy218

SRC = ("failures220.py","FAILURES220.md")


def violations(row):
    if row["abstained"]:
        return []
    return [p for p,v in zip(base.P,row["fit"]["weights"])
            if p<=157 and abs(Q(v))>1+base.eighth_down(p)]


def diagnostic(row,table):
    # A failed envelope cannot justify a cutoff. Retain the literal
    # formula solely to measure errors on these forecasts as well.
    w = row["fit"]["weights"]
    s,r = base.S[-1],row["r"]
    z = s-1j*row["omega"]
    a = np.exp(base.normal(s,r)-base.normal(z,r))
    results = {}
    for p in base.MENU:
        term = base.pair(a*base.shifted_ratio(w[:base.P.index(p)+1],z))
        results[str(p)] = base.candidate(row["forecasts"]["raw"][-1],term,Q(table[str(p)]["D"]))
    for p,k in (("31","short"),("157","primary")):
        require(results[p]["term"]==row["terms"][k] and results[p]["w"]==row["forecasts"][k][-1],
                "Diagnostic changed a reading")
    return results


def budget(row,table):
    bad = violations(row)
    if not bad:
        return base.budget(row,table)
    require(row["fit"]["faults"],"A new unflagged envelope failure needs its own exclusion")
    return dict(packet=row["packet"],abstained=False,chosen=None,candidates=diagnostic(row,table),
                outside=bad,diagnostic_only=True,reason="Fitted coefficient outside envelope")


def run(args):
    mod = policy216 if args.stage=="policy" else strategy218
    with patch.object(policy216,"budget",budget),patch.object(mod,"SRC",(*mod.SRC,*SRC)):
        band220.run(args)


if __name__=="__main__":
    run(options(__doc__,("policy","strategy")))
