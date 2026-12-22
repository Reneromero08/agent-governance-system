"""Compare withheld values, Gauss sums and true channel pairings after both commits.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer partner, center, shift polynomial and periodic remainder from two anonymous banks of complex values
OFF-FRAME: finite reflection search, bounded polynomial and Fourier families, canonical gamma interpolator, high precision
"""
from emit import *
import math
from collections import Counter
def reflection(b,data,s):
    pi=R.pi()
    z=s+R(1-b)/2
    if isinstance(data,int):
        w=z+R(data-1)/2
        return (-1)**(data//2)*C(2*pi)**(data-2*w)*w.gamma()/(data-w).gamma()
    value=C(1)
    for q,j,t in data:
        w=z+C(0,R(t)/6)
        par=dirichlet_char(q,j).parity()
        gauss=sum(u*C(0,2*pi*n/q).exp() for n,u in enumerate(coeffs(q,j),1))
        eps=gauss/(C(0,1)**par*R(q).sqrt())
        need(abs(eps).contains(1),"root")
        value*=C(R(q)/pi)**(w-R(1)/2)*((w+par)/2).gamma()/(((1-w)+par)/2).gamma()/eps
    return value

labels=load("labels")
need(labels==dict(left=left,right=right),"key drift")
calls=load("prediction")
signatures=load("signatures")
fit=load("fit")
total=Counter()
details=[]
errors=[]
for idx,(i,r,x) in enumerate(zip(left,calls,signatures,strict=True)):
    b,data=items[i]
    if isinstance(data,str):
        total["control_rejections"]+=int(r is None)
        continue
    total["regular"]+=1
    if r is None or (r["b"],right[r["j"]])!=(b,i):
        continue
    total["paired"]+=1
    if isinstance(data,int):
        total["weights"]+=int(x==dict(weight=data,scale=1))
    else:
        total["conductors"]+=int(math.prod(q for q,j,t in data)==x["conductor"])
        for (q,j,t),(v,p) in zip(sorted(data,key=lambda a:a[2]),x["slots"],strict=True):
            total["shift_and_parity"]+=int(abs(R(v)-R(t)/6)<R("1e-16") and p==dirichlet_char(q,j).parity())
    checks=[]
    for z,y in zip(targets,r["responses"],strict=True):
        truth=value(i,b-z,True)
        law=reflection(b,data,z)
        highval=value(i,z)
        need((law*highval-truth).contains(0),"independent formula")
        scale=max(R(1),abs(truth))
        err=(abs(dec(y["value"])-truth)/scale).upper()
        const=(abs(dec(y["constant"])-truth)/scale).lower()
        passed=err<R("1e-14")
        total["values"]+=int(passed)
        total["ratios"]+=int(abs(law-dec(y["ratio"]))<R("1e-14")*max(R(1),abs(law)))
        total["constant_rejected"]+=int(const>R("1e-14"))
        errors.append(err)
        checks.append([err.str(8),const.str(8)])
    o=fit[idx]["options"][0]
    details.append([idx,r["j"],b,o["h"],o["degree"],len(o["model"]["terms"]),checks])
out=dict(counts=dict(total),worst=max(errors).str(12),details=details)
print(dict(total),out["worst"])
save("audit",out)
