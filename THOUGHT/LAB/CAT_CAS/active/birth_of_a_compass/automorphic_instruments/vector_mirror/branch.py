"""Use only two phase values and one adjusted sign on the original requests.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
from core import *
guard(["acts","right","mirrors","pilots"],"branch")
def solve(t,m,u0,pilot):
    p=t["period"]
    s=t["origin"]
    a,b,c=t["queries"]
    n=m["N"]
    need(n%(p*p)==0,"scale factor")
    D=n//(p*p)
    M=Mat([[R(a) for a in row] for row in m["matrix"]])
    v=M[a,b]*M[s,s]/(M[a,s]*M[s,b])
    root,=[j for j in range(1,(p+1)//2) if v.overlaps((2*R.pi()*j/p).cos())]
    f=read(pilot[0],28)
    g=read(u0["side"],48)
    def turn(i):
        return C(0,-2*R.pi()*i/p).exp()
    def phase(i,z):
        j,=[j for j in range(p) if (turn(j)*f[i]).overlaps(z)]
        return j
    x=phase(a,g[0])
    y=phase(b,g[1])
    options=[j for j in range(p) if (j*j-4*x*y+D*root*root)%p==0]
    need(len(options) in (1,2),"discriminant")
    if len(options)==2:
        w=(g[2]/(f[c]*turn(x+y))).imag
        need(not w.contains(0),"unresolved orientation")
        sign=1 if w>0 else -1
        cross,=[j for j in options if sign*turn(j).imag>0]
    else:
        sign=0
        cross=options[0]
    result=dict(D=D,square=root**2%p,first=x,second=y,candidates=options,sign=sign,
                third=(x+y+cross)%p)
    print(result)
    return result
save("branch",[solve(*args) for args in zip(*map(load,["acts","mirrors","right","pilots"]),strict=True)])
