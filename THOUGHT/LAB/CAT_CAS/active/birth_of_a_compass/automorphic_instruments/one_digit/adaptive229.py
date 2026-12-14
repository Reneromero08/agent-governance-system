"""Verify scalar algebra and constants for the adaptive three-reading obstruction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh adaptive229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes
"""

from fractions import Fraction as Q
import subprocess

from cover210 import proof as arithmetic
from digitbase import HERE,options,finish,pins,require
from order212 import engine
from theory194 import proof
from verify188 import find_lean_binary
from verify214 import threshold


def run(write):
    name = "adaptive229.json"
    require(not write or not (HERE/name).exists(),"Already sealed")
    src = pins("AdaptiveLaw.lean","adaptive229.py","theory194.py","verify188.py",
               "verify214.py","order212.py","cover210.py","prove210.py")
    env = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    law = proof("AdaptiveLaw",("derivative","reserve","apart"))
    # For all r <= 1/8, |x| <= 2 and cosines p,q in [-1,1].
    r = Q(1,8)
    inner_min = (1-r*r)**2 - 8*r*r
    lower = inner_min - 16*r**3
    upper = (1+r*r)*(1+8*r*r) + 16*r**3
    limits = {"numerator_low":lower,"numerator_high":upper,
              "ratio_low":lower/(1+r)**8,"ratio_high":upper/(1-r)**8}
    clauses = []
    for a,b in [(0,inner_min),(Q(4,5),lower),(upper,Q(6,5)),
                (Q(1,4),Q(4,5)/(1+r)**8),(Q(6,5)/(1-r)**8,4),
                (2*4*Q(1,20),2*Q(1,4)),(Q(3,100),Q(1,20))]:
        clause,ok = threshold(Q(a),Q(b),True)
        require(ok,"False margin")
        clauses.append(clause)
    receipt = arithmetic({"adaptive":clauses})
    require(receipt["counts"]=={"adaptive":7} and env==engine(),"Audit drift")
    values = {k:str(v) for k,v in limits.items()}
    print(law["status"],values)
    finish(name,src,write,engine=env,version=version,law=law,limits=values,arithmetic=receipt,
           scope="Derivative numerator identity, reserve, incompatible errors and rational constants. "
                 "Complex modulus, calculus, continuous inversion and the circle argument are on paper.")


if __name__=="__main__":
    run(options(__doc__).write)
