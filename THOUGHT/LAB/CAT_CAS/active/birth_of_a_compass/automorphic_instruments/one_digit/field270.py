"""Uniform bounds from inversion alone. The maximum of the actual wave is unknown.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify270.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a nonempty wave family and recover an invariant after erasure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four existing odd Picard seed windows, no spectral search
OFF-FRAME: mathematical calibration of partial measurements on a Dirichlet billiard
"""
from fractions import Fraction as F
from flint import arb,acb,ctx,fmpz_mat
import numpy as np
from spatial269 import ball,fixed,Q,D,J,up,down,norm
from transfer252 import angle
from peel227 import need,mode,encoded,save
from sample242 import seeds

MODES=[(a,b) for a in range(2,37) for b in range(1,a) if a*a+b*b<=36**2]
M=[a*a+b*b for a,b in MODES]
N=sorted(set(M))
LOW=[i for i,m in enumerate(M) if m<=14**2]
RINGS=[(F(h,1000),F(41*k,1000)) for h in (350,405,520,610) for k in range(1,16)]
W=10**13
TICK=10**5


def anchor(center,order,scale):
    # At height (r0-2)/(2 pi sqrt(m)) Fourier projection bounds every
    # unnormalized coefficient by sqrt(m)/2 times the field supremum.
    x=center-2
    s=arb(1)/20
    v=x*s.sin()
    derivative=(31*s-v).exp()*(s*(arb.pi()/(2*v)).sqrt()+1/v)
    lower=scale*acb(x).bessel_k(order).real-derivative/D
    need(x*lower>4*arb(2).sqrt()*arb.pi(),"Uniform projection failed")


def shells(start,height,scope):
    # Pair rows have total height below four. For the domain, take the
    # maximum at y=1/sqrt(2) of the decreasing shifted Gaussian envelope.
    t=2*arb.pi()*height*arb(1).sin()
    h=start
    need(t*h>2,"Gaussian")
    first=scope*(2*h+1)*(h+1)*(31-h*t).exp()
    ratio=arb((2*h+3)*(h+2))/((2*h+1)*(h+1))*(-t).exp()
    need(ratio<1,"Convergent")
    return first/(1-ratio)


def omitted():
    return up(Q*shells(36,arb(35)/100,4))


def global_bound(m):
    # Supremum of the spatial mode on the entire fundamental domain.
    h=1/arb(2).sqrt()
    x=2*arb.pi()*arb(m).sqrt()*h
    candidates=[]
    for j in (6,10,20,30,50,70,90,100,120,140):
        a=arb(j)/100
        v=x*a.sin()
        need(v>arb(1)/2,"Maximum at lowest height")
        candidates.append(up(Q*2*h*(31*a-v).exp()*(arb.pi()/(2*v)).sqrt()))
    return min(candidates)


def setup():
    # Fixed geometry and a common analytic derivative bound for all r in [28,31].
    ctx.prec,ctx.threads=288,1
    bounds=[up(arb(m).sqrt()*Q/2) for m in M]
    shifts=[F(1,20),F(1,5),F(1,2),F(9,10),F(5,4)]
    shifts=[(ball(t),ball(t).sin(),(31*ball(t)).exp()) for t in shifts]
    def part(y,p):
        def derivative(x):
            charges=[]
            for s,sn,ex in shifts:
                v=x*sn
                z=ex*(-v).exp()*(s*(arb.pi()/(2*v)).sqrt()+1/v)
                charges.append(up(Q*z))
            return min(charges)
        xs={m:2*arb.pi()*arb(m).sqrt()*ball(y) for m in N}
        dr={m:derivative(x) for m,x in xs.items()}
        spatial=[]
        for j in range(16):
            t=arb.pi()*(2*j+1)/128
            a,b=2*arb.pi()*ball(p)*t.cos(),2*arb.pi()*ball(p)*t.sin()
            sa=[(a*i).sin() for i in range(37)]
            sb=[(b*i).sin() for i in range(37)]
            L=[fixed(ball(y)*(sa[u]*sb[v]-sa[v]*sb[u])) for u,v in MODES]
            delta=sum((abs(x)+1)*dr[m]*c for x,m,c in zip(L,M,bounds,strict=True))
            spatial.append((L,delta))
        return xs,spatial
    rows=[]
    for h,r in RINGS:
        d=h*h+r*r
        need(F(35,100)<=h<h/d and h+h/d<4,"Heights")
        rows.append((part(h,r),part(h/d,r/d)))
    return bounds,rows


def matrix(geometry,r):
    bounds,rows=geometry
    ctx.prec,ctx.threads=288,1
    center=ball(F(r))
    need(center-1/arb(D)>28 and center+1/arb(D)<31,"Seed range")
    scale=(arb.pi()*center/2).exp()
    order=acb(0,center)
    def at(x):
        if x>105:
            # The same shifted Gaussian bound used in omitted().
            need((31-105*arb(1).sin()).exp()*Q<1,"Spatial truncation")
            return 0
        z=acb(x).bessel_k(order)
        need(z.imag.contains(0),"Real kernel")
        return fixed(z.real*scale)
    out=[]
    anchor(center,order,scale)
    paid=[]
    tail=omitted()
    for (X,P),(Y,R) in rows:
        A={m:at(x) for m,x in X.items()}
        B={m:at(x) for m,x in Y.items()}
        # For two products of rounded integers the errors in Q^2 units
        # are <= |L| + |K| + 1 each. Keep all products as exact integers.
        common=sum((abs(A[m])+abs(B[m])+2)*c for m,c in zip(M,bounds,strict=True))
        for (l,dl),(v,dv) in zip(P,R,strict=True):
            out.append([x*A[m]+y*B[m] for x,y,m in zip(l,v,M,strict=True)])
            fee=common+sum((abs(x)+abs(y))*c for x,y,c in zip(l,v,bounds,strict=True))
            paid.append((fee*D+dl+dv+D*Q**2-1)//(D*Q**2)+tail)
    need(len(out)==960,"Inversion pair count")
    return out,paid


def targets():
    den=angle((2,1),64)[1]
    need(abs(den)>F(98,100),"Gas normalization")
    eye=[[Q*int(j==i) for i in range(len(M))] for j in LOW]
    rows=list(eye)
    for j in J:
        terms=[]
        for z,m in zip(MODES,M,strict=True):
            power=acb(-arb(7)/2,-arb(87*j)/200)*(arb(m)/5).log()
            t=ball(angle(z,64)[1]/den)*power.exp()
            terms.append((fixed(t.real),fixed(t.imag)))
        rows.extend([list(v) for v in zip(*terms,strict=True)])
    return rows


def gas_tail():
    # Eight disjoint unit squares per first-octant point. Integrate
    # |z|^-6 in the plane outside 36 - 1/sqrt(2).
    d=1/arb(2).sqrt()
    return (125*arb(5).sqrt()/(2*ball(F(98,100)))*
            (1+d/36)**6*arb.pi()/(16*(36-d)**4))


def inverse(geometry,rows,seed):
    A,fees=matrix(geometry,seed)
    caps=geometry[0]
    # BLAS only proposes signed integer multipliers for the next check.
    v=np.asarray(A,dtype=float)[:,1:]/float(Q**2)
    rhs=np.asarray(rows,dtype=float)[:,1:].T/Q
    dual=v@np.linalg.solve(v.T@v+9e-12*np.eye(v.shape[1]),rhs)
    need(np.isfinite(dual).all() and np.max(abs(dual))*W<2**60,"Candidate size")
    weights=np.rint(dual.T*W).astype(np.int64).tolist()
    exact=(fmpz_mat(weights)*fmpz_mat(A)).tolist()
    # For each real row the result is center * a_21 plus error * sup.
    def combine(ids,roundoff):
        def length(xs):
            return abs(xs[0]) if len(xs)==1 else norm(*xs)
        errors=[length([rows[i][j]*W*Q-int(exact[i][j]) for i in ids])
                for j in range(1,len(M))]
        rem=sum(x*y for x,y in zip(errors,caps[1:],strict=True))
        loss=sum(length([weights[i][j] for i in ids])*e for j,e in enumerate(fees))
        mid=[arb(rows[i][0]*W*Q-int(exact[i][0]))/(W*Q**2) for i in ids]
        reserve=arb(rem)/(W*Q**3)+arb(loss)/(W*Q)+arb(roundoff*sum(caps))/Q**2
        return mid,reserve
    pred=[combine([i],0) for i in range(len(LOW))]
    mass=arb(0)
    leakage=shells(14,1/arb(2).sqrt(),1)
    for i,([center],err) in zip(LOW,pred,strict=True):
        b=arb(global_bound(M[i]))/Q
        mass+=b*abs(center)
        leakage+=b*err
    need(leakage<1 and mass>0,"First mode not proved nonzero")
    # M <= mass |a_21| + leakage M. Round the sup ratio up.
    ratio=up(mass/(1-leakage))
    def window(a,b):
        return [down(TICK*a),up(TICK*b)]
    def coeff(i):
        ([value],err)=pred[i]
        return window(value-ratio*err,value+ratio*err)
    def disk(i):
        (x,y),err=combine([i,i+1],2)
        radius=(err+gas_tail())*ratio
        center=abs(acb(x,y))
        need(center>radius,"Magnitude possibly zero")
        return center-radius,center+radius
    n=len(LOW)
    a,b=disk(n)
    c,d=disk(n+2)
    return dict(seed=seed,ratio=ratio,leading_charge=up(TICK*mass),
                feedback=up(TICK*leakage),mode10=coeff(1),mode13=coeff(2),
                first=window(a,b),second=window(c,d),
                log_difference=window((a/d).log(),(b/c).log()))


def run():
    need(M[:3]==[5,10,13] and LOW[:3]==[0,1,2],"First coefficients")
    geometry=setup()
    rows=targets()
    out=[]
    for seed in seeds()[:4]:
        out.append(inverse(geometry,rows,seed))
        print(out[-1],flush=True)
    return dict(unit=TICK,rows=out,pairs=960,modes=len(M),resolved=len(LOW),
                tail=up(Q*gas_tail()),tail_unit=Q)


if __name__=="__main__":
    save("field270.json",encoded(run()),mode())
