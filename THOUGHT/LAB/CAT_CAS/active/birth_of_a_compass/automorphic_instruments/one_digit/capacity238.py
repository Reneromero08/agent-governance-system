"""Count future-distinguishable histories with inner and outer projection cells.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh capacity238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from itertools import combinations_with_replacement
from math import prod
from bound235 import load,pins
from read235 import UNIT
from peel227 import encoded,save,mode,need

N = 256


def multisets(a,b,c):
    # Inputs are bit sets of eligible second-axis cells for three rows.
    # Count ordered triples, triples fixed by one transposition and triples
    # fixed by a 3-cycle. Inclusion-exclusion over the six matchings.
    x,y,z = a.bit_count(),b.bit_count(),c.bit_count()
    d,e,f = (a&b).bit_count(),(b&c).bit_count(),(a&c).bit_count()
    g = (a&b&c).bit_count()
    ordered = (6*x*y*z-3*(x*e*e+y*f*f+z*d*d)-6*d*e*f
               +6*(d*e+e*f+f*d)*g+g**3-3*(d+e+f)*g*g)
    swap = d*z+e*x+f*y-(d+e+f)*g+g*g
    return (ordered+3*swap+2*g)//6


def table(n,unit,p,q,errors):
    # Signed slopes -p/unit and q/unit. Use boxes for the MINIMA of the
    # reported lists. Each true rank value differs from its minimum by <= E.
    need(p>0 and q>0 and unit>0 and n>0 and min(errors)>=0,"Domain")
    limits = tuple(4*(unit+t)+e for t,e in zip((p,q),errors,strict=True))
    widths = tuple((2*m+n)//n for m in limits)
    def cells(m,w,e):
        for i in range(n):
            a = -m+i*w
            yield a-e,a+w-1+e
    (u,v) = [list(cells(*r)) for r in zip(limits,widths,errors,strict=True)]
    inner,outer = [],[]
    limit = 4*(p+q)
    for l,h in u:
        keep = allow = 0
        for j,(s,t) in enumerate(v):
            if h-s<=limit and t-l<=limit and q*h+p*t<=limit*unit and q*l+p*s>=-limit*unit:
                keep |= 1<<j
            if l-t<=limit and s-h<=limit and q*l+p*s<=limit*unit and q*h+p*t>=-limit*unit:
                allow |= 1<<j
        inner.append(keep)
        outer.append(allow)
    return limits,widths,inner,outer


def lower(inner,widths,errors):
    # Three cells with increasing first and decreasing second axis.
    # Ensure all possible endpoint lists stay sorted and in range.
    n = len(inner)
    dx,dy = (1+(max(0,2*e-1)+w-1)//w for w,e in zip(widths,errors,strict=True))
    prev = [[1]*(n+1) for _ in range(n+1)]
    for k in range(3):
        sums = [[0]*(n+1) for _ in range(n+1)]
        for i,mask in enumerate(inner):
            run = 0
            for j in range(n):
                if (mask>>(n-1-j))&1:
                    run += prev[max(0,i-dx+1)][max(0,j-dy+1)]
                sums[i+1][j+1] = run+sums[i][j+1]
        prev = sums
    return sums[n][n],dx,dy


def upper(outer):
    return sum(multisets(*v) for v in combinations_with_replacement(outer,3))


def params():
    a,b = (load("bound236.json")["options"][k] for k in (1,7))
    return UNIT,-a["c"],b["c"],(a["cap"],b["cap"])


def study(n):
    unit,p,q,errors = params()
    limits,widths,inner,outer = table(n,unit,p,q,errors)
    # Every inner cell is wholly in range. The expanded box lies inside
    # the exact projection domain, hence its minima satisfy |a|<=M.
    l,dx,dy = lower(inner,widths,errors)
    h = upper(outer)
    block = (prod(widths)*prod(2*e+1 for e in errors))**3
    lo,hi = l*block,h*block+1
    return dict(n=n,limits=limits,widths=widths,errors=errors,steps=[dx,dy],
                cells=[l,h],unit=unit,p=p,q=q,block=block,lower=lo,upper=hi,
                bits=[(lo-1).bit_length(),(hi-1).bit_length()])


def run(write):
    obj = study(N)
    print(obj)
    obj["inputs"] = pins("capacity238.py","bound236.json","read235.py","bound235.py")
    save("capacity238.json",encoded(obj),write)


if __name__=="__main__":
    run(mode())
