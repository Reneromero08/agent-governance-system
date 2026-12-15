"""Verify the final-step reserve and test the normalization objection.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh jointproof259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from grade254 import load,check
from theory194 import proof
from peel227 import save,mode,need,lock,digest,encoded

LAWS = tuple("productRule corner cross integrate advance terminal drop below".split())
SOURCE = ("CompassJoint.lean","jointproof259.py","jointreview259.json","jointcheck259.json",
          "joint259.json","JOINTPLAN259.md","joint259.py","jointcheck259.py",
          "thin258.json","theory194.py","verify188.py")


def challenge():
    # Reconstruct the proposed counterexample to the final-step reserve.
    rho = F(1,2)
    N = F(99999,100000)*(1-rho)
    epsilon = F(1,10**8)
    need(rho**44<=epsilon/100000,"Transient")
    out = {}
    for k,q in (("review",N),("normalized",epsilon*N)):
        x = F(1)
        for _ in range(44):
            x = q+rho*x
        threshold = q+epsilon*(1-N)
        out[k] = dict(permitted=q<=epsilon*N,forcing=str(q),
                      terminal=str(x),threshold=str(threshold),passed=x<=threshold)
    need(all(r["passed"]==r["permitted"] for r in out.values()),"False objection")
    return out


def run():
    a,b = load("joint259.json"),load("jointcheck259.json")
    for d in (a,b):
        check(d["inputs"])
    need(a["unit"]==b["unit"]==10**18 and
         a["rows"]["1/2"]["joint"]<=b["independent"]<=20166311424504040 and
         a["cells"]==620*621//2,"Integer endpoint")
    return dict(certificate=proof("CompassJoint",LAWS),review=challenge(),
                scope="Eight local identities and inequalities. Analytical and numerical bounds are separate.")


if __name__=="__main__":
    create = mode()
    inputs = {f:digest(lock(f)) for f in SOURCE}
    save("jointproof259.json",encoded(dict(inputs=inputs,**run())),create)
