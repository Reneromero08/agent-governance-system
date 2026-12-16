"""Propose finite spatial rows. None of their fitting residuals certify the wave.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families
"""
from levels240 import solve
from sample242 import seeds
from peel227 import save,mode,encoded,need,lock


def run():
    lock("PLAN271.md")
    rows=[]
    for i,s in enumerate(seeds()[4:],4):
        w,err=solve(s,23,56,288)
        need(max(err)<1e-8,"Unstable proposal at "+s)
        rows.append(dict(id=i,seed=s,r=format(w.k.r,".16f"),
                         coefficients=[format(x,".18f") for x in w.coef]))
        if i<12 or i%8==0:
            print(i,s,format(max(err),".3g"),flush=True)
    return dict(radius=23,rows=rows)


if __name__=="__main__":
    save("trials271.json",encoded(run()),mode())
