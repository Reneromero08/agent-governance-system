"""Linear maps from odd coordinates to critical values, using the inferred factor.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a missing Euler factor by discovering a finite dilation restoring reflection
OFF-FRAME: weight two prime level cusp spaces, trivial character, odd good Hecke traces and a bounded dilation alphabet
"""
from read import *
from flint import acb as C,acb_mat as CM
def disk(z,e):
    b=R(0,e.upper())
    return z+C(b,b)
def put(z):
    return [pack(z.real),pack(z.imag)]


def predict(b,law,y):
    N=b["level"]
    roots,v,_,_,G=algebra(b)
    V=A([[prod([x]*k) for k in range(len(roots))] for x in roots])
    a2=(V*A(G.inv()*Mat(len(roots),1,y["t2"]))).entries()
    s=C(1,"1.25")
    c=2*R.pi()/R(N).sqrt()
    q=(-c).exp()
    err=4*q**145/(1-q)
    k=[(C(c*n).gamma_upper(s)*(-s*(c*n).log()).exp()) for n in range(1,145)]
    dk=[(c*n).expint(1)/n for n in range(1,145)]
    scale=(s*c.log()).exp()/s.gamma()
    basis=[]
    values=[]
    checks=[]
    for i,r in enumerate(y["series"]):
        eps=r["sign"]
        x=[R(0),R(1)]
        for n in range(2,145):
            if n%2:
                p=gcdprime(n)
                z=v[p][i]*x[n//p]
                if not n%(p*p):
                    z-=p*x[n//(p*p)]
            else:
                z=a2[i]*x[n//2]
                if not n%4:
                    z-=2*x[n//4]
            x.append(z)
        basis.append([x[j] for j in law["indices"]])
        def val(step):
            a=sum(x[n]*k[n-1] for n in range(1,145,step))
            return scale*disk(a+eps*a.conjugate(),err/c)
        z=val(1)
        values.append(z)
        slope=2*sum(x[n]*dk[n-1] for n in range(1,145))+R(0,err.upper())
        checks.append(dict(value=put(z),omit=put(val(2)),slope=pack(slope) if eps==-1 else None))
    u=CM(basis).solve(CM([[z] for z in values])).entries()
    return dict(N=N,linear=list(map(put,u)),rows=checks)


guard(["signals","prefix","forecast"],"critical")
save("critical",[predict(*x) for x in zip(load("signals"),load("prefix"),load("forecast"),strict=True)])
