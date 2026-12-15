"""Recover outer differences and construct a finite noisy side code for every remaining mean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh outer257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from math import ceil,prod
from pathlib import Path
from flint import ctx

from bridge256 import split
from frame257 import angle,norms,MAX
from limits257 import BASE,EPS,BUDGET,scale,price,bound,two
from residual257 import inverse,sharpen
from peel227 import need,digest,lock,mode,save,encoded


def digits(error):
    return ceil(2/(EPS-error/2)) if error<2*EPS else None


def converse(p,z):
    # A norm above MAX/5 occurs only to power one, possibly
    # with a ramified factor of norm two or four. Thus the signal
    # part involving it is linear. Use double the contrast for the
    # ordered-pair routine, halve the gap and keep its larger mass.
    need(all(n//p in (1,2,4) for n in norms() if n%p==0),"Unexpected multiple")
    h = F(30001,10**6)
    x = two(z,(F(2),F(-2),h,-h),(F(2),F(-2),-h,h))
    cap = F(x["common"])/2
    k = x["price"]+1
    need(BASE/2**k<cap<=BASE/2**(k-1),"Half displacement")
    return dict(lower=k,cap=str(cap),doubled=x)


def run():
    ctx.prec,ctx.threads = 128,1
    w,tail,_ = inverse()
    _,s = angle((2,1),64)
    out = {}
    for p,z in split().items():
        if p*5<=MAX:
            continue
        b = bound(z)
        v = F(b["contrast"])*BUDGET
        k = price(v)
        t = abs(angle(z,64)[1])
        test = converse(p,z)
        before = digits(v*BASE/2**33)
        repair = None
        if before>67:
            repair = sharpen(F(p,5),w,tail)
            # Replace only the H error, leaving the anchor unchanged.
            easier = 4*abs(s)/t*scale(F(p,5))*F(repair["error"])+20*BUDGET*F(b["anchor"])
            v = min(v,easier)
        need(test["lower"]<=price(v),"Crossed")
        sizes = {j:digits(v*BASE/2**j) for j in range(31,39)}
        need(min(sizes.values())==67,"Asymptote")
        out[p] = dict(**test,old=k,multiplier=str(v),upper=price(v),correction=repair,
                      sizes=sizes)
        if repair:
            print(p,k,price(v),before,sizes[33],flush=True)
    need(len(out)==233,"Disk")
    table = {}
    for j in range(31,39):
        sizes = [v["sizes"][j] for v in out.values()]
        worst = max(F(v["multiplier"]) for v in out.values())*BASE/2**j
        table[j] = dict(bits=(prod(sizes)-1).bit_length(),sizes=dict(Counter(sizes)),
                        worst=str(worst))
    return dict(rows=out,table=table,upper=max(v["upper"] for v in out.values()),
                lower=max(v["lower"] for v in out.values()))


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in ("residual257.py","residual257.json","frame257.py",
                         "limits257.py","atlas256.py","bridge256.py","frontier255.py")}
    src["outer257.py"] = digest(Path(__file__).read_bytes())
    result = run()
    print(result["lower"],result["upper"],[t["bits"] for t in result["table"].values()])
    save("outer257.json",encoded(dict(inputs=src,**result)),write)
