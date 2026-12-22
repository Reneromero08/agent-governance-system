"""Explain the failed residue-zero control without changing the instrument.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh diagnose296.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover an omitted Gaussian prime from global automorphy
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 56.20 <= r < 58.20
OFF-FRAME: cross-parity numerical diagnostic under supplied Hecke symmetry
"""

from math import pi,sqrt
from verify296 import check,pin,save,read,SEAL


def run():
    check(pin("forecast296.json")==SEAL,"forecast")
    data = read("forecast296.json")
    # z/p has no translation before inversion. Height after inversion is >1.
    heights = [h*sqrt(1021)/(h*h+x*x+y*y)
               for x,y in data["sites"] for h in (1.04,1.19)]
    arg = min(heights)*2*pi*sqrt(5)
    check(min(heights)>1 and arg>120,"no cutoff explanation")
    equality = [x["action"]==x["broken"] and x["full"]==x["omit"]
                for row in data["rows"] for x in row["fits"]]
    check(all(equality),"actual deletion")
    print("identical arrays",len(equality),"minimum argument",arg)
    save("diagnosis296.json",dict(forecast=SEAL,minimum_argument=arg,
         heights=heights,identical=equality,cutoff=120))


if __name__=="__main__":
    run()
