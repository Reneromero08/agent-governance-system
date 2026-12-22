"""Free square interpolation at 2, then a conjectured generating function.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate repeated prime action from the prime square coefficient on signed waves
OFF-FRAME: level one holomorphic ring, even bounded weight, exact scalar observations, supplied coprime factorization for interpretation
"""
from design import *
guard(["actions","calibration"],"predicted")
def transfer(r,calib):
    d,J=r["d"],r["J"]
    m=r["moments"][0]
    w=Mat(m[:d])
    coeff=Mat([[calib[j] for j in J]])*Mat([[row[j] for j in J] for row in m[:d]]).inv()
    need(coeff*w==Mat([calib]),"residual")
    a=ints(coeff)[0]
    u=-a[0]
    need(u>0 and u&(u-1)==0 and a[1:]==[0,1]+[0]*(d-3),"unexpected polynomial")
    e=u.bit_length()-1
    pred={}
    # Coefficients of 1/(1-Xz+c*z^2). The continuation is a supplied guess.
    for p,v in zip(P,r["moments"]):
        c=p**e
        if p!=2:
            for j,b in enumerate(B):
                pred[p*p*b]=v[2][j]-c*v[0][j]
        x=[row[0] for row in v]
        pred[p**3]=x[3]-2*c*x[1]
        pred[p**4]=x[4]-3*c*x[2]+c*c*x[0]
        pred[p**5]=x[5]-4*c*x[3]+3*c*c*x[1]
    sec={p:v[2][0] for p,v in zip(P,r["moments"])}
    for (p,q),z in zip(combinations(P,2),r["cross"]):
        pred[(p*q)**2]=z-p**e*sec[q]-q**e*sec[p]+(p*q)**e*m[0][0]
    need(sorted(pred)==test,"target set")
    return dict(free=a,exponent=e,values=[pred[n] for n in test])
result=[transfer(r,c) for r,c in zip(load("actions"),load("calibration"),strict=True)]
save("predicted",result)
print("free fits",len(result),"exponents",sorted(set(r["exponent"] for r in result)))
