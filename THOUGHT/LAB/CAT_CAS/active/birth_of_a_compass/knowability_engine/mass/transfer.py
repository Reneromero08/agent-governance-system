"""Check a thermal ambiguity and the arithmetic of a shifted frequency.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as Q
from math import factorial
from design import D, save, require
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"conductor"))
from bank import count,forms,mass,prime


def thermal():
    even=[1,0,6,0,1]
    odd=[0,4,0,4,0]
    require(sum(even)==sum(odd)==8 and all(a*b==0 for a,b in zip(even,odd)),"disjoint")
    moments=[sum((a-b)*(D+j)**k for j,(a,b) in enumerate(zip(even,odd))) for k in range(5)]
    require(moments==[0,0,0,0,24],"fourth difference")
    # For a gamma density with scale d/k, differentiating in d gives
    # P_{r+1}(u)=(u-4-r)P_r(u)-u*P'_r(u), u=kx/d.
    p=[1]
    for r in range(4):
        n=[0]+p
        for j,c in enumerate(p):
            n[j]-=(4+r+j)*c
        p=n
    sq=sum(a*b*factorial(3+i+j)//6 for i,a in enumerate(p) for j,b in enumerate(p))
    require(sq==24*840, "polynomial moment")
    mellin=Q(105,D**4)
    bounded_sq=Q(sq,64*D**8)
    require(bounded_sq < mellin**2 < Q(1,2**64),"control precision")
    return dict(even=even,odd=odd,moments=moments,poly=p,norm_squared=sq,
                mellin=str(mellin),bounded_squared=str(bounded_sq))


def shift():
    p=227
    require(prime(p) and count((1,1,8),p)==2 and pow(-155,(p-1)//2,p)==p-1,"witness")
    require(all(count(f,5*p)==0 for f in forms(155)), "all foreign classes silent")
    # The only fundamental strict multiple of 31 up to 155 is 155.
    require([d for d in range(62,156,31) if d%4==3 or d%16 in (4,8)]==[155],"multiples")
    require(all(any(mass(f)==2 for f in forms(d)) for d in [31,155,527,2635]),
            "nonreal characters")
    table=[(x,y,x*y) for x in [-1,1] for y in [-1,1]]
    require(all(1 in row for row in table),"odd product")
    # At sigma=28.5, a signal 2/p^sigma is smaller than one part in 2^222.
    require(4*2**444 < p**57,"attenuation")
    return dict(prime=p,index=5*p,foreign_classes=[list(f) for f in forms(155)],signs=table)


if __name__=="__main__":
    data=dict(thermal=thermal(), shift=shift())
    save("transfer",data)
    print(data["thermal"],data["shift"]["prime"])
