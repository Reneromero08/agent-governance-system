"""Independent conditional row enclosures for the first four Gaussian powers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh measure278.py --shard 0 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure the fourth prime power separately and test two-point support
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 existing numerical seed intervals, no new bands
OFF-FRAME: conditional identification by normalized even-sector inversion
"""
import argparse
from math import ceil,pi
from pathlib import Path
import numpy as np
from scipy.linalg import lstsq
from flint import arb, arb_mat, ctx
from refine252 import Tight
from sample242 import seeds
from peel227 import need, digest, encoded, save

# No Hecke coefficient products in the design. Unit, sine and odd data
# never supply the values of the target columns (unit is normalized).
TARGETS = [(2,1),(4,3),(11,2),(24,7),(3,2),(4,1),
           (7,4),(7,6),(11,10),(12,5),(15,8)]
# (2+i)(4+i)=7+6i; (3+2i)(4+i)=10+11i; (3+2i)^2=5+12i.
SCALE = 10**16
FILES = ("PLAN278.md","measure278.py","refine252.py","cosine252.py",
         "even230.py","sample242.py","scan239.json","levels240.json",
         "levels241.json","levels242.json")


def up(v):
    return int((v*SCALE).upper().ceil().unique_fmpz())


def box(v):
    return [-up(-v),up(v)]


def tail(h,m,g):
    # For either image at height Y >= h, Y <= 5 and length > m,
    # Y |K_ir(2 pi Y l)| <= sqrt(Y)/(2 sqrt(l)) exp(-2 pi h l).
    u = (-2*arb.pi()*h).exp()
    ratio = u*(m+2)/(m+1)*((2*arb(m)+5)/(2*m+3))**2
    need(h>arb(1)/5 and m>=16 and ratio<1,"tail domain")
    return g*4*(m+1)*(2*m+3)**2*u**m/(1-ratio)


class Grid(Tight):
    def radial_subset(self,y,m):
        original = self.freq
        self.freq = {n:v for n,v in original.items() if n<=m*m}
        try:
            return self.radial(y)
        finally:
            self.freq = original

    def equations(self):
        n = len(self.modes)
        count = sum(q*(q+1)//2 for q in (self.q,16))
        A,D = arb_mat(count,n),arb_mat(count,n)
        pen = arb_mat(count,1)
        data = [(k,a,b,a*a+b*b,2 if b==0 or a==b else 4)
                for k,(a,b) in enumerate(self.modes)]
        row = 0
        for num,q in zip(self.heights,(self.q,16),strict=True):
            y = arb(num)/1000
            orig = self.radial(y)
            base_tail = tail(y,self.m,self.g)
            cache = {}
            def trig(x):
                return [(2*j*x).cos_pi() for j in range(self.m+1)]
            grid = [arb(2*i+1)/(4*q) for i in range(q)]
            basis = [trig(x) for x in grid]
            for i,x in enumerate(grid):
                for j in range(i+1):
                    z = grid[j]
                    den = x*x+z*z+y*y
                    h = y/den
                    need(den<1 and h<5,"one inversion")
                    key = (2*i+1)**2+(2*j+1)**2
                    if key not in cache:
                        limit = max(16,min(self.m,ceil((float(self.r)*pi/2+40)/(2*pi*float(h)))))
                        cache[key] = (limit**2,self.radial_subset(h,limit),tail(h,limit,self.g))
                    end,refl,loss = cache[key]
                    u,v,o,p = basis[i],basis[j],trig(-x/den),trig(z/den)
                    rest = arb(0)
                    for k,a,b,t,w in data:
                        f = (u[a]*v[b]+u[b]*v[a])*w
                        c,d,e = orig[t]
                        value,slope,fee = f*c,f*d,abs(f)*e
                        if t<=end:
                            l = (o[a]*p[b]+o[b]*p[a])*w
                            c,d,e = refl[t]
                            value -= l*c
                            slope -= l*d
                            fee += abs(l)*e
                        A[row,k],D[row,k] = value,slope
                        rest += fee*self.sizes[k]
                    pen[row,0] = base_tail+loss+rest*self.delta**2
                    row += 1
        need(count==row,"coverage")
        return A,D,pen


def solve(i,seed):
    ctx.threads,ctx.prec = 1,192
    h = int(float(seed)*9)
    m = ceil((pi*float(seed)/2+36)/(2*pi*h/1000))
    g = Grid(seed,m,m+1,(h,674))
    a,d,pen = g.equations()
    n = len(g.modes)
    arr,der = [np.asarray(t.tolist(),dtype=float) for t in (a,d)]
    x = [arb(1)]+[arb(0,s) for s in g.sizes[1:]]
    def solve_rows(indices,cancel):
        B = arr[:,1:]
        if cancel:
            v = np.array([float(t.mid()) for t in x])
            B = np.column_stack((B,der@v))
        scale = np.linalg.norm(B,axis=0)
        rhs = np.eye(len(scale))[np.asarray(indices)-1]
        w,_,rank,_ = lstsq((B/scale).T,(rhs/scale).T,cond=1e-13,lapack_driver="gelsy")
        # Rank affects efficiency only. Check every witness in balls.
        L = arb_mat(w.T.tolist())
        C,D,P = L*a,L*d,arb_mat(abs(w.T).tolist())*pen
        out = []
        for j,k in enumerate(indices):
            leak = sum(abs(C[j,l]-int(k==l))*g.sizes[l] for l in range(1,n))
            drift = g.delta*abs(sum(D[j,l]*x[l] for l in range(n)))
            out.append((-C[j,0],leak,drift,P[j,0]))
        return out,int(rank)
    low = [j for j,(a0,b0) in enumerate(g.modes) if j and a0*a0+b0*b0<=144]
    first,_ = solve_rows(low,False)
    for k,(v,*e) in zip(low,first,strict=True):
        x[k] = x[k].intersection(v+arb(0,sum(e)))
    last,rank = solve_rows([g.modes.index(t) for t in TARGETS],True)
    return dict(id=i,seed=seed,h=h,m=m,rank=rank,equations=a.nrows(),columns=n,
                checks=g.tests,coeff=[box(v+arb(0,sum(e))) for v,*e in last],
                fees=[[up(t) for t in e] for _,*e in last])


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard",type=int,choices=range(3),required=True)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--write",action="store_true")
    which.add_argument("--check",action="store_true")
    args = ap.parse_args()
    pins = {f:digest(Path(f).read_bytes()) for f in FILES}
    rows = []
    seq = seeds()
    for i in range(args.shard,76,3):
        row = solve(i,seq[i])
        rows.append(row)
        print(i,"equations",row["equations"],"fourth width ticks",
              row["coeff"][3][1]-row["coeff"][3][0],flush=True)
    save(f"powers278_{args.shard}.json",encoded(dict(inputs=pins,scale=SCALE,
         targets=TARGETS,rows=rows)),args.write)
