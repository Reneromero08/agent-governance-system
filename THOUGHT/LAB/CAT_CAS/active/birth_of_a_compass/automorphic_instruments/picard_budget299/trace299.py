"""Descriptive check only. Read the three older retained anchors, never the targets.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify299.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict the paired error of hidden Gaussian prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard spectrum on 62.30 <= r < 64.30
OFF-FRAME: numerical diagnostic under supplied automorphy and noise assumptions
"""
import json,sys
from pathlib import Path
from math import sqrt
sys.path.insert(1,str(Path(__file__).resolve().parent.parent/"one_digit"))
from design282 import check,pin,save

def run():
    w=json.loads(Path("waves299.json").read_bytes())
    R=[(2,1),(3,2),(4,1)]
    out=[]
    for row in w["rows"]:
        for f,addr in zip(row["fits"],w["addresses"],strict=True):
            def coefficient(p,t):
                return f[p]["coef"][addr[p].index(list(t))]
            # Positive octant for the cosine sector, including prime squares.
            k=[1+coefficient("even",tuple(sorted((x*x-y*y,2*x*y),reverse=True)))
                 -coefficient("even",(x,y))**2 for x,y in R]
            norm2=sum(coefficient("odd",p)**2 for p in R)
            check(min(k)>0 and norm2>=1,"anchor convention")
            out.append(dict(r=f["r"],diagonal=k,trace=sum(k),first=sqrt(k[0]),
                            size=sqrt(sum(k)),fraction=k[0]/sum(k),
                            discrepancy=abs(sum(k)-k[0]*norm2)))
    save("trace299.json",dict(input=pin("waves299.json"),script=pin("trace299.py"),rows=out))
    for key in ["first","size","fraction","discrepancy"]:
        print(key,min(r[key] for r in out),max(r[key] for r in out))
if __name__=="__main__":
    run()
