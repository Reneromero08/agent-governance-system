"""Post-grade corollary for every optional subset, without enumerating subsets.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as F
from math import log2
from ledger23 import need,read,pin,save,T,E


def run():
    grades=read("grades")
    data=[]
    for p,panel in enumerate(grades["panels"]):
        n=panel["n"]
        dx=F(panel["rules"]["left_error"])
        key=read("private")["panels"][p]
        # Check using exact fractions. Every feasible marginal has l1 diameter
        # at most 2*n*dx and each original mode has strictly positive lower end.
        diameter=2*n*dx
        need(diameter<F(365,10**9),"linear diameter")
        audits=[]
        for case in panel["rows"]:
            if case["kind"]!="valid":
                continue
            r=key["recipes"][case["index"]]
            k=case["k"]
            need(case["calibrated"]["positive"]==k==len(set(r["ids"])),"locked coordinates")
            need(F(min(r["w"]),sum(r["w"]))>2*dx,"all present weights mandatory")
            m=n-k
            step=F(1,2**41*max(m,1))
            # Any subset can turn on at this step. Every response is in [-1,1].
            need(2*m*step<F(case["slack"]) and m*step<1,"all subsets simultaneously")
            need(case["H0_at_least"]==case["H0_with_left_at_most"]==log2(m+1),"sizes")
            audits.append(dict(label=case["label"],index=case["index"],mandatory=k,
                               step=str(step),support_bits=m,support_count=2**m,
                               size_count=m+1,size_bits=log2(m+1)))
        need(len(audits)==11,"standard packets")
        data.append(dict(n=n,all_linear_diameter=str(diameter),rows=audits))
        print(n,float(diameter),[(c["label"],c["support_bits"]) for c in audits])
    save("boundary",dict(panels=data,grades=pin("grades.json"),source=pin("boundary.py")))


if __name__=="__main__":
    run()
