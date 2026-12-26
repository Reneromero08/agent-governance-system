"""Check the dimension and inherited error bound of the sparse gas argument.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bound.py
"""
from fractions import Fraction as Q
from hashlib import sha256
from math import isqrt
from pathlib import Path
import json

gas=Path(__file__).resolve().parent.parent/"gas"


def counts(d):
    # Enumerate the reduced domain by b and divisors of (d+b*b)/4.
    pairs=single=0
    for b in range(d%2,isqrt(d//3)+1,2):
        product=(d+b*b)//4
        for a in range(max(1,b),isqrt(product)+1):
            c,r=divmod(product,a)
            if r:
                continue
            if not b or b==a or a==c:
                single+=1
            else:
                pairs+=1
    return pairs,single


def check():
    raw=(gas/"design.json").read_bytes()
    if sha256(raw).hexdigest()!="ae8e26db07122cfb88a9e922c5fcf8770d937207f9f113eae0d3479ecb3b9c4b":
        raise ValueError("reference operator")
    cert=json.loads(raw)["certificate"]
    ns=[counts(x["d"]) for x in cert]
    m=sum(p for p,_ in ns)
    unpaired=sum(s-1 for _,s in ns)
    if (len(ns),m,unpaired)!=(78,4473,190):
        raise ValueError("class census")
    # Worst possible span dimension, including the constant vector.
    cap=m+1
    sites=(9*cap+3)//4
    if sites!=10067 or any(15*n+10*k>25*(2*k-3*n)
                            for n in range(1,cap+1) for k in [(9*n+3)//4]):
        raise ValueError("barriers")
    if Q(1,5)+Q(2,15)!=1-Q(2,3):
        raise ValueError("scores")
    # The frame factor sqrt(1+(N-1)*off) is bounded by 1+N*off.
    j=5*Q(9,4)*Q(1,2**32)*(1+Q(12288,10**25))+111*(Q(2,10**20)+Q(1,2**45))
    if j>=5*Q(53,10**11):
        raise ValueError("channel output")
    # Multiply the whole recorded certificate by five, including the residual.
    ceiling=5*max(Q(x["joint_e12"],10**12) for x in cert)+Q(1,2**48)
    if not ceiling<Q(11463,10**8)<Q(1,8192):
        raise ValueError("share budget")
    grid=json.loads((gas/"window.json").read_text())["heights_nonnegative"]
    print(m,"inverse pairs,",unpaired,"other nonidentity classes,",sites,"site upper bound")
    print("error below 114.63 ppm, grid / upper bound =",float(Q(grid,sites)))
    print("No sparse quadrature or raw readings were generated.")


if __name__=="__main__":
    check()
