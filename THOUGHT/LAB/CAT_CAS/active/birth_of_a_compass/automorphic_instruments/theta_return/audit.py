"""Full operator and independent Hurwitz audit, after scoring. Preserve all cases.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the obstruction to reflection from odd theta observations and transfer to complex gas
OFF-FRAME: signed unit residues, reciprocal heights, discrete exponent family, later odd character probes
"""
from common import *
from math import gcd
from flint import dirichlet_char

def check(q,r,row,z,truth):
    m=len(r)
    h=q//2
    S=arb_mat([[2*(2*pi*i*j/q).sin()/arb(q).sqrt() for j in range(1,h+1)] for i in range(1,h+1)])
    P=arb_mat([[int(a==b) for b in range(1,h+1)] for a in r])
    A=P*S
    gap=A-unpackmat(row["B"])*P
    if row["ask"]:
        gap-=unpackmat(row["V"])*take(A,row["ask"])
    operator=maximum(gap)
    need(operator<tol,"all columns")
    for c in z["characters"]:
        chi=dirichlet_char(q,c["id"])
        for ref,x,s in zip(c["reference"],truth,points(),strict=True):
            y=sum(chi(a)*value(t) for a,t in zip(r,x,strict=True))
            u=(1+s)/2
            y/=acb(q/pi)**u*u.gamma()
            need(abs(y-value(ref))<tol,"Hurwitz")
    need(m==z["m"] and z["decoded"] and z["d"]==z["expected"],"identity")
    need(z["spatial"][0]==3*(m-z["d"]) and z["gas"][0]==2*(m-z["d"]),"holdout")
    return float(operator)

def audit():
    scores=get("scores")
    cases={z["q"]:z for z in scores}
    need(sorted(cases)==list(range(5,36,2)) and len(scores)==16,"complete")
    maximum_error=max(check(q,r,row,cases[q],truth) for (q,r),row,truth in
                      zip(get("secret"),get("law"),get("truth"),strict=True))
    chars=[c for z in scores for c in z["characters"]]
    need(all(c["primitive"]==c["predicted"]==c["dual"] for c in chars),"dual")
    by_type=[]
    for primitive in [True,False]:
        rows=[c for c in chars if c["primitive"]==primitive]
        by_type.append(dict(primitive=primitive,count=len(rows),real=sum(c["real"] for c in rows),
                            self=sum(c["self"] for c in rows),root=sum(c["root"] for c in rows),
                            full=sum(sum(c["full"]) for c in rows),scalar=sum(sum(c["blind_self"]) for c in rows)))
    total=lambda key:[sum(z[key][i] for z in scores) for i in range(4)]
    return dict(panels=len(scores),visible=len(chars),defect=sum(z["d"] for z in scores),
                paid=4*sum(z["m"]**2 for z in scores),characters=by_type,operator=maximum_error,
                spatial=total("spatial"),gas=total("gas"))

if __name__=="__main__":
    result=audit()
    print(result)
    record("audit",result)
