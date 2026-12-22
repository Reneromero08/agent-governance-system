"""Build blinded packets from grid pixels. No analytic coefficients in the mixer.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish radial signatures from arithmetic by reusing spatial wave samples
OFF-FRAME: supplied Picard windows, cosine sector, calibrated spatial grids and coherent channel gains
"""
from budget import read
from base import *
from secrets import SystemRandom
def stats(arr):
    a,b,c,d,z=arr
    return a*c/b**2,b*d/c**2,z/a
def blend(x,y,t):
    return [t*a/x[0]+(1-t)*b/y[0] for a,b in zip(x,y)]
def encode(u):
    return integer(u*10**24)
def run():
    data={}
    rows=[]
    for i in range(7):
        m=read(i)
        for h in hs:
            f=h//2
            q=[a+mult(h)*b for a,b in m[f:f+4]]
            need(all(a>0 for a in q),"positive")
            data[i,h]=q+[2**(41+f)*m[f][1]]
            rows.append(([i,i,i,h],stats(data[i,h]),None))
    for h in hs:
        for i,b,j in combinations(range(7),3):
            goal=stats(data[b,h])[0]
            def value(t):
                return stats(blend(data[i,h],data[j,h],t))
            lo,hi=arb(0),arb(1)
            need(value(lo)[0]<goal<value(hi)[0],"bracket")
            for _ in range(150):
                t=(lo+hi)/2
                if value(t)[0]<goal:
                    lo=t
                else:
                    hi=t
            z=value(t)
            need(encode(z[0])==encode(goal),"imitation")
            rows.append(([i,b,j,h],z,encode(t)))
    if "--check" in sys.argv:
        order=get("order")
    else:
        order=list(range(len(rows)))
        SystemRandom().shuffle(order)
    need(sorted(order)==list(range(210)),"order")
    record("order",order)
    rows=[rows[k] for k in order]
    record("key",[[u,t] for u,_,t in rows])
    record("first",[encode(z[0]) for _,z,_ in rows])
    record("returns",[[encode(z[1]),encode(z[2])] for _,z,_ in rows])
if __name__=="__main__":
    run()
