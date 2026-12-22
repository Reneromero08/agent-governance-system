"""Arithmetic propagation through the masked fit and fresh dual.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify299.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict the paired error of hidden Gaussian prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard spectrum on 62.30 <= r < 64.30
OFF-FRAME: numerical diagnostic under supplied automorphy and noise assumptions
"""
import numpy as np
from scipy.linalg import qr,solve_triangular
import geometry298 as g

ETA=1e-10


def tau(coord):
    n=sum(x*x for x in coord)
    return sum(n%i==0 for i in range(1,n+1))


def propagate(rows,test,k):
    # Apply the inverse only on the desired functionals, in scaled coordinates.
    M=np.vstack([b.mask@b.A(k)[:,1:] for b in rows])
    J=np.vstack([b.mask@b.H(k) for b in rows])
    scale=np.linalg.norm(M,axis=0)
    Q,R=qr(M/scale,mode="economic")
    def pull(v):
        return solve_triangular(R.T,(v/scale).T,lower=True).T@Q.T
    F=np.vstack([b.A(k)[:,1:] for b in test])
    H=np.vstack([b.H(k) for b in test])
    D,stats=g.dual(test,k)
    ids=rows[0].hidden
    S=np.eye(len(ids))[[ids.index(t) for t in g.TARGETS]]
    weights=np.array([tau(t) for t in ids])
    norm=lambda a: np.linalg.norm(a,axis=1)
    T=pull(D@F)
    base=D@H-S
    mixed=np.abs(base-T@J)@weights
    direct=ETA*norm(D)
    indirect=ETA*norm(T)
    simple=np.abs(base)@weights+direct
    anchor=0.
    if rows[0].parity=="even":
        idx=[rows[0].free.index(t)-1 for t in [(4,3),(2,1)]]
        L=pull(np.eye(len(scale))[idx])
        b,c=np.abs(L@J)@weights+ETA*norm(L)
        t=256*(b+4*c+c*c)
        g.check(0<=t<1,"uncertain anchor radicand")
        anchor=float(t/(1+np.sqrt(max(0,1-t))))
    stats.update(budget=(mixed+direct+indirect).tolist(),raw=simple.tolist(),
                 mixed=mixed.tolist(),fit=indirect.tolist(),read=direct.tolist(),
                 anchor=anchor,coupling=float(abs(J).max()))
    return stats


def run():
    plan=g.pin("PLAN299.md")
    knots=g.bank()
    probes=[g.kernel(r) for r in np.linspace(g.LO,g.HI,9)]
    scan=g.frozen(*g.SCAN,"odd",knots)
    leak=max(b.leak(k) for k in probes for b in scan)
    results=[]
    for m,q in g.FITS:
        designs={p:(g.frozen(m,q,p,knots),g.fresh(m,q,p)) for p in g.PARITIES}
        for k in probes:
            a={p:propagate(*designs[p],k) for p in g.PARITIES}
            leak=max(leak,*[v["coupling"] for v in a.values()])
            mean=np.asarray(a["even"]["budget"])
            odd=np.asarray(a["odd"]["budget"])
            gap=odd+(2+odd)*a["even"]["anchor"]
            results.append(dict(r=k.r,m=m,mean=mean.tolist(),gap=gap.tolist(),
                total=(mean+gap).tolist(),raw=np.add(a["even"]["raw"],a["odd"]["raw"]).tolist(),
                box=np.maximum(mean,gap).tolist(),**a))
    labels=[]
    for i,n in enumerate(g.NORMS):
        top=max(results,key=lambda a:a["total"][i])
        worst=lambda key:max(a[key][i] for a in results)
        yes=worst("total")<1e-5
        legacy=all(a[p]["gain"][i]<1e4 and a[p]["error"][i]<1e-6 for p in g.PARITIES for a in results)
        live=min(a[p]["live"][i] for p in g.PARITIES for a in results)
        labels.append(dict(norm=n,yes=yes,legacy=legacy,live=live,
            radius=n**.5<=63.30*2**.5/(2*np.pi),budget=worst("total"),
            mean=top["mean"][i],gap=top["gap"][i],r=top["r"],m=top["m"],
            raw=worst("raw"),box=worst("box")))
        print(n,yes,worst("total"),live,flush=True)
    return dict(plan=plan,labels=labels,grids=results,leak=leak,eta=ETA,
                ok=leak<1e-8 and all(row["live"]>.1 for row in labels if row["yes"]))
