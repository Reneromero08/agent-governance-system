"""Check normalized joint ranks exactly. Rebuild gas through a distinct basis and quadrature formula.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide an unknown modular weight with finite precision in the complex gas and on its reflection line
OFF-FRAME: known center coordinates, level one spaces, bounded absolute error, arbitrary complex mixtures
"""
from instrument import *
from flint import fmpz_poly as F, fmpz_mat as Z
def alternative():
    def E(m,c):
        return F([1]+[c*sum(i**m for i in range(1,n+1) if not n%i)
                      for n in range(1,N+1)])
    a=E(3,240)
    b=E(5,-504)
    diff=a**3-b**2
    d=F([int(diff[n])//1728 for n in range(N+1)])
    need(all(d[n]*1728==diff[n] for n in range(N+1)),"discriminant")
    return {k:[d.mul_low(a.pow_trunc(i,N+1),N+1).mul_low(b.pow_trunc(j,N+1),N+1)
               for i in range(24) for j in range(16) if 4*i+6*j==k-12] for k in weights}

def rank_certificate(forms):
    ps=[2,3,5,7,11,13,17,19,23,29,31,37,41,43]
    table={k:[[g[p]*p**(47-k//2) for g in forms[k]] for p in ps] for k in weights}
    for k,h in combinations(weights,2):
        z=Z([x+y for x,y in zip(table[k],table[h])])
        need(z.rank()==z.ncols(),"normalized weights")
    return len(weights)*(len(weights)-1)//2
def analytic(k,t,forms):
    s=C(k//2+2,t)
    r=k-s
    eps=(-1)**(k//2)
    # L(s) = sum a_n n^-s Q(s,2 pi n) + root gamma ratio * sum a_n n^-r Q(r,2 pi n).
    chi=eps*C(tau)**(s-r)*r.gamma()/s.gamma()
    cells=[]
    for n in range(1,N+1):
        x=C(tau*n)
        cells.append(C(n)**(-s)*x.gamma_upper(s,regularized=1)
                     +chi*C(n)**(-r)*x.gamma_upper(r,regularized=1))
    err=abs(C(tau)**s/s.gamma())*tail
    return [sum(g[i]*cells[i-1] for i in range(1,N+1))+box(err) for g in forms]
def maxentry(m):
    return max(x.abs_upper() for row in m.tolist() for x in row)
def bound(maps,out):
    pattern=out["gas"]["critical_pattern"]
    pairs=list(combinations(trio,2))
    rows=[]
    for i,r in enumerate(pattern):
        a,b=[maps[k].tolist()[i] for k in pairs[r]]
        w=2+sum(abs(x) for x in a+b)
        rows.append([(x-y)/w for x,y in zip(a,b)])
    mat=M(rows)
    inv=invert(mat)
    resid=maxentry(inv*mat-M([[int(i==j) for i in range(7)] for j in range(7)]))
    print("raw interval inverse residual",resid,flush=True)
    need(7*resid<1,"inverse residual cannot prove invertibility")
    vals=[1/sum(abs(x) for x in row) for row in inv.tolist()]
    r=min(vals,key=lambda v:v.lower())
    need(r.overlaps(R(out["gas"]["radius"])),"radius disagreement")
    return fmt(r),fmt(resid)
def phase(out):
    # Cancel the common gamma phase using complex integer products.
    from math import prod
    answer=[]
    for t in freq[:7]:
        ratios={}
        for k in weights:
            u=prod(C(m,t) for m in range(1,k//2))
            ratios[k]=(-1)**(k//2)*u/u.conjugate()
        for a,b in combinations(weights,2):
            distance=abs(ratios[a]-ratios[b])
            if distance.contains(0):
                answer.append([a,b,t])
            actual=abs(ratio(a,t)-ratio(b,t))
            need(actual.overlaps(distance),"phase")
    need(answer==[out["line"]["exception"]],"extra ties")
    return answer
if __name__=="__main__":
    data=load("result")
    forms=alternative()
    count=rank_certificate(forms)
    tie=phase(data)
    print(count,tie,flush=True)
    # Recheck all of the primary matrices by comparing the maps in alternate coordinates.
    _,primary=matrix_data()
    checked={}
    errors=[]
    for k in trio:
        rows=[analytic(k,t,forms[k]) for t in freq]
        checked[k]=M(rows[7:])*invert(M(rows[:7]))
        via_primary=M(primary[k][7:])*invert(M(primary[k][:7]))
        diff=checked[k]-via_primary
        need(all(x.contains(0) for row in diff.tolist() for x in row),"alternative failed")
        err=maxentry(diff)
        need(err<R("1e-42"),"loose check")
        errors.append(fmt(err))
    r,resid=bound(checked,data)
    report=dict(normalized_pairs=count,phase_ties=tie,map_errors=errors,gas_radius=r,residual=resid)
    print(report)
    save("independent",report)
