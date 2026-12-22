"""Eliminate unknown local translations in the negative-height integral.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: acquire masked critical directions by eliminating spatial reflection defects
OFF-FRAME: occupied Picard parents, common calibration, level one reflection, local Hecke recurrence
"""
from base import *
from flint import arb_mat,acb_poly
from functools import cache
def dot(x,y):
    return sum((a*b for a,b in zip(x,y,strict=True)),0)
def projector(rows,J):
    # Any numerical multipliers are valid. Re-evaluate the residual as a ball.
    M=arb_mat([r[1:] for r in rows]).mid()
    T=M.transpose()
    A=T*M
    for i in range(J):
        A[i,i]+=arb("1e-8")
    L=A.solve(T).mid()
    W=[list(r) for r in L.tolist()]
    eq=[[dot(w,c) for c in zip(*rows)] for w in W]
    # Enclose every possible local sequence. No preferred point estimate.
    b=[arb(1)]+[ball(i+1) for i in range(1,J+1)]
    for _ in range(4):
        b=[b[0]]+[b[i].intersection(-dot([x-int(i==k) for k,x in enumerate(r)],b))
                  for i,r in enumerate(eq,1)]
    need(all(dot(r,b).contains(0) for r in rows),"defect residual")
    def apply(v):
        raw=dot(v,b)
        res=[a-dot([z.mid() for z in v[1:]],c) for a,c in zip(v,zip(*eq),strict=True)]
        dual=dot(res,b)
        return acb(raw.real.intersection(dual.real),raw.imag.intersection(dual.imag))
    return apply,b
def evaluate(obs,a):
    n=norm(a)
    w=phase(a)
    k,t=mesh(n)
    last=obs["end"]
    J=2+(last-obs["start"]+k-1)//k
    data={j:unrect(z) for j,z in enumerate(obs["samples"],obs["start"])}
    error=noise("1e-45")
    hold=data.pop(-3)
    def g(j):
        return data[j] if j<=last else acb(0)
    @cache
    def high(j):
        return [w**m*g(j+m*k) for m in range(J+1)]
    def folded(j):
        return high(j) if j>=0 else [u.conjugate() for u in high(-j)]
    rows=[]
    for j in range(-obs["start"]+1):
        if j==3:
            continue
        v=[x-y.conjugate() for x,y in zip(high(j),high(-j))]
        v[0]+=error
        if j:
            rows.append([p.real for p in v])
        rows.append([p.imag for p in v])
    apply,b=projector(rows,J)
    def low(j):
        x,y,z=folded(j),folded(j+k),folded(j+2*k)
        # Multiply by the unknown first power via its tridiagonal action.
        r=[u+w*w*v/n-w*((y[m-1] if m else 0)+(y[m+1]/n if m<J else 0))
           for m,(u,v) in enumerate(zip(x,z))]
        r[0]+=error
        return r
    extent=last+2*k
    down=[low(-j) for j in range(1,extent+1)]
    back=apply(down[2])
    up=acb_poly([g(j) for j in range(last+1)])
    lower=[acb_poly(list(col)) for col in zip(*down)]
    ans=[]
    control=[]
    for j in ticks:
        z=acb(0,t*j/4).exp()
        v=[t*f(z.conjugate())*z.conjugate() for f in lower]
        top=t*up(z)
        v[0]+=top
        ans.append(rect(apply(v)+noise("1e-20")))
        control.append(rect(top))
    return dict(values=ans,head=control,held=rect(hold),predicted=rect(back),
                check=back.overlaps(hold),power=box(arb(n).sqrt()*b[1]),unknowns=J,
                samples=len(data),constraints=len(rows))
if __name__=="__main__":
    j=int(sys.argv[1])
    f="high"+str(j)
    out="moments"+str(j)
    protect([f],out)
    ans=[evaluate(x,ideals[j]) for x in get(f)]
    print(j,sum(r["check"] for r in ans),sum(not unrect(x).contains(0) for r in ans for x in r["values"]),flush=True)
    record(out,ans)
