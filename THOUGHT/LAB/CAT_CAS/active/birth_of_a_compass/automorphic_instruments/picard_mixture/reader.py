"""Read a single channel with no centers, roster or grade files.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolate a second Picard line and test one angular projection on four branches
OFF-FRAME: certified full-level spectrum, supplied Hecke laws, resolved angular coefficients, exact symmetry sector
"""
from pathlib import Path
from hashlib import sha256
import json,sys
from fractions import Fraction
from flint import arb,acb,ctx
def need(ok,msg):
    if not ok:
        raise ValueError(msg)
def get(name):
    return json.loads(Path(name+".json").read_text())
def record(name,x):
    if "--check" in sys.argv:
        need(x==get(name),"drift "+name)
    else:
        with open(name+".json","x") as f:
            f.write(json.dumps(x,separators=(",",":"))+"\n")
ctx.prec,ctx.threads=448,1

Z=10**16
ctx.prec=160
def box(v):
    def ceil(x):
        return int((x*Z).upper().ceil().unique_fmpz())
    return [-ceil(-v),ceil(v)]
def unpack(z):
    return arb(z[0]).union(arb(z[1]))/Z
def rect(v):
    return [box(v.real),box(v.imag)]
def unrect(z):
    return acb(*map(unpack,z))

from flint import acb_mat
sys.path.insert(0,str(Path("../two_masks").resolve()))
from observe import guard
P=[(2,1),(3,2),(4,1)]


def recover(h):
    x0,x1=h[1].real,h[2].real
    x2,x3=h[4].real+x0,h[8].real+2*x1
    var=x0*x2-x1*x1
    need(x0>0 and var>0,"tag rank")
    s=(x3*x0-x2*x1)/var
    prod=(s*x1-x2)/x0
    disc=s*s-4*prod
    need(disc>0,"tag coincidence")
    centers=[(s-disc.sqrt())/2,(s+disc.sqrt())/2]
    out={}
    missing=[arb(0) for j in range(5)]
    for k,root in enumerate(centers):
        other=centers[1-k]
        def row(m):
            return (h[2*m]-other*h[m])/(root-other)
        a=row(1).real
        need(a>0,"zero sum")
        means=[]
        scaled=[]
        for u,v in P:
            n=u*u+v*v
            phase=acb(u,-v)**4/n**2
            means.append(row(n).real/(2*phase.real*a))
            scaled.append(row(n).imag/(2*phase.imag))
        c8=(acb(2,-1)**8/5**4).real
        d2=(row(25).real/a-(1+2*c8)*means[0]**2+2*c8)/(2*c8-1)
        need(d2>0,"anchor square")
        contrast=scaled[0]/d2.sqrt()
        need(abs(contrast)>0,"zero contrast")
        gaps=[g/contrast for g in scaled]
        out["tag"+str(k)]=root
        for j,sign in enumerate((1,-1)):
            out["weight"+str(k)+str(j)]=(a+sign*contrast)/2
            for i in range(3):
                out["prime"+str(k)+str(j)+str(i)]=means[i]+sign*gaps[i]
        # Imaginary moment of the mixture from the product of pure angular moments.
        for i,(m,n) in enumerate([(13,13),(13,17),(17,17)]):
            u,v=row(m),row(n)
            # At a square the two prime-power lower terms have real sum.
            missing[i]+=(u.real*v.imag+u.imag*v.real)/a
        for i,sgn in enumerate((1,-1)):
            missing[3+i]+=means[2]*scaled[1]+sgn*means[1]*scaled[2]
    out.update({"hidden"+str(i):z for i,z in enumerate(missing)})
    return out


def solve():
    h={int(n):unrect(z) for n,z in get("packet").items()}
    H=acb_mat([[h[r*s] for s in [1,9,13,17]] for r in [1,2,5,10]])
    det=H.det()
    need(abs(det)>0,"rank unresolved")
    mid={n:acb(v.real.mid(),v.imag.mid()) for n,v in h.items()}
    out=dict(det=rect(det),point={k:box(v) for k,v in recover(mid).items()},
             propagated={k:box(v) for k,v in recover(h).items()},
             naive=box((h[13]*h[17]/h[1]).imag))
    record("predictions",out)


if __name__=="__main__":
    guard(["packet","predictions"] if "--check" in sys.argv else ["packet"],"predictions")
    solve()
