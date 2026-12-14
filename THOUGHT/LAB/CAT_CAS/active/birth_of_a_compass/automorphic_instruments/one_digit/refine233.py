"""After grading, suppress first-order spectral drift on low cosine modes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh refine233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
import numpy as np
from scipy.linalg import lstsq
from flint import arb,arb_mat,ctx
from even230 import Inversion
from grade230 import LEVELS,enclose
from grade233 import PRIMES,grade
from peel227 import HERE,need,encoded,mode,save,digest,lock

SRC = ("grade233.py","grade233.json","blind233.json","instrument233.json",
       "even230.py","grade230.py","peel227.py")


def make(rows,targets):
    obs = [v+arb(0,sum(cost)) for v,*cost in rows]
    d,m,v = obs[:3]
    need(1+v-m*m>0,"Unresolved square root")
    A = (1+v-m*m).sqrt()
    gaps = [2*A]+[2*(z-m*y)/A for y,z in zip(obs[3:6],obs[6:],strict=True)]
    return dict(triple=list(map(enclose,[d,m+A,m-A])),gaps=list(map(enclose,gaps)),
                coefficients=list(zip(targets,map(enclose,obs),strict=True)))


class Tangent(Inversion):
    def radial(self,y):
        # For real spectral drift use a direct bound on |K''|/2 over
        # the entire interval. Keep the parent's derivative enclosure.
        rows = super().radial(y)
        for n,(v,d,_) in rows.items():
            z = self.freq[n]*y
            theta = (self.r/z).atan()
            b = z*theta.cos()
            gauss = self.g*y*((self.delta-self.r)*theta-b).exp()*(arb.pi()/(2*b)).sqrt()
            rows[n] = (v,d,gauss*(theta**2+1/b)/2)
        return rows


def refined(seed):
    # Same equations at the same heights. Ask for a left inverse that
    # also vanishes on the low-frequency columns of the first derivative.
    s = Tangent(seed,22,21,(571,642))
    targets = [(1,1),(2,1),(4,3),*PRIMES[1:],(7,4),(7,6),(9,8)]
    idx = [s.modes.index(p) for p in targets]
    a,d,e = s.equations()
    n = len(s.modes)
    arr,der = [np.array(x.tolist(),dtype=float) for x in (a,d)]
    def fit(radius):
        low = [i for i,(u,v) in enumerate(s.modes) if u*u+v*v<=radius**2]
        design = np.column_stack([arr[:,1:],der[:,low]])
        scale = np.linalg.norm(design,axis=0)
        rhs = np.eye(design.shape[1])[np.array(idx)-1]
        w,_,rank,_ = lstsq((design/scale).T,(rhs/scale).T,cond=1e-13,lapack_driver="gelsy")
        # Even rank loss is allowed here. The float fit proposes a row.
        # Verify it directly against ALL original columns in ball arithmetic.
        L = arb_mat(w.T.tolist())
        B,D = L*a,L*d
        C = arb_mat([[abs(u) for u in row] for row in L.tolist()])
        E = C*e
        rows = []
        for j,col in enumerate(idx):
            zero = sum(abs(B[j,k]-int(k==col))*s.sizes[k] for k in range(1,n))
            first = s.delta*sum(abs(D[j,k])*s.sizes[k] for k in range(n))
            second = s.delta**2*sum(E[j,k]*s.sizes[k] for k in range(n))
            tail = s.tail()*sum(C[j,k] for k in range(C.ncols()))
            rows.append((-B[j,0],zero,first,second,tail))
        return rows
    rows = fit(9)
    result = make(rows,targets)
    result["parts"] = [[enclose(x)[1] for x in row[1:]] for row in rows]
    return result


def run(write):
    ctx.prec,ctx.threads = 144,1
    src = {f:digest((HERE/f).read_bytes()) for f in SRC}
    src["refine233.py"] = digest((HERE/"refine233.py").read_bytes())
    old = json.loads((HERE/"grade233.json").read_bytes())
    pred = json.loads(lock("blind233.json"))
    data = json.loads(lock("instrument233.json"))
    refs = dict(primary=[],conjugate=[])
    for seed,base in zip(LEVELS,old["refs"]["primary"],strict=True):
        row = refined(seed)
        for key in ("triple","gaps"):
            for (a,b),(c,d) in zip(row[key],base[key],strict=True):
                need(max(a,c)<=min(b,d),"Inconsistent enclosures")
        d,a,b = row["triple"]
        refs["primary"].append(row)
        refs["conjugate"].append(dict(triple=[d,b,a],gaps=[[-y,-x] for x,y in row["gaps"]]))
        print(seed,row["gaps"][-1],flush=True)
    out = {name:grade(pred["groups"][name],r,data) for name,r in refs.items()}
    for name,score in out.items():
        print(name,score["alice"],[(r["clean"]["correct"],r["clean"]["open"],
              r["clean"]["wrong"],r["over"],r["pressure_over"]) for r in score["bob"]])
    save("refine233.json",encoded(dict(inputs=src,unit=10**12,refs=refs,results=out)),write)


if __name__=="__main__":
    run(mode())
