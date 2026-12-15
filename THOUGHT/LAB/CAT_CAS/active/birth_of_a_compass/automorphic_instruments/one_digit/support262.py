"""Audit the cost of simultaneous optimal estimation from bounded linear readings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh support262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from collections import Counter
from fractions import Fraction as F
from grade254 import load,check
from peel227 import need,digest,lock,mode,save,encoded
from theory194 import proof

SRC = ("support262.py","CompassSites.lean","theory194.py","verify188.py","sites262.py",
       "sites262.json","BASIS262.md","rays262.json","grade254.py","peel227.py")
LAWS = tuple("priced estimator feasible removal indistinguishable required".split())


def run():
    cert = load("sites262.json")
    check(cert["inputs"])
    opt = cert["optima"]
    unit = opt["unit"]
    reports = opt["results"]
    groups = []
    usage = Counter()
    cumulative = []
    prices = load("rays262.json")["quotes"]
    need(opt["verified"]==len(reports)==len(prices)==10,"Missing objective")
    for k,(r,t) in enumerate(zip(reports,prices,strict=True)):
        g = {i for i,v in t["dual"] if v}
        need(r["accepted"] and r["index"]==k and len(g)==139,"Structure")
        need(0<r["deletion"] and 0<r["minimum_price"] and 0<r["step"] and
             0<r["optimum"][0]<r["optimum"][1],"Nonpositive")
        # Expose a weaker strictly positive loss using only public
        # integers. Allow one tick of slack for every lower endpoint.
        need(r["step"]*r["gain"]<=unit*min(r["box"],r["slack"]),"Public step")
        need(2*r["step"]*r["minimum_price"]>=r["deletion"]*unit,"Public deletion")
        groups.append(g)
        usage.update(g)
        cumulative.append(len(usage))
    uniq = [sum(usage[i]==1 for i in g) for g in groups]
    need(sorted(usage)==cert["schedule"] and max(usage)<opt["grid"],"Union")
    gap = F(min(t["deletion"] for t in reports),2*unit)
    need(gap>F(6,10**16),"Gap")
    result = dict(optimal=len(usage),single=len(groups[0]),all=sorted(set.intersection(*groups)),
                  union=cumulative,new_only=uniq,histogram=sorted(Counter(usage.values()).items()),
                  expense=opt["deletions"],public_loss=str(gap),proof=proof("CompassSites",LAWS))
    print("Ten simultaneous linear guarantees",result["optimal"],cumulative,result["all"])
    return result


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("support262.json",encoded(dict(inputs=src,**run())),write)
