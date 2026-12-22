"""Source. Direct Hurwitz expansion and modular Mellin evaluation.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer partner, center, shift polynomial and periodic remainder from two anonymous banks of complex values
OFF-FRAME: finite reflection search, bounded polynomial and Fourier families, canonical gamma interpolator, high precision
"""
from wire import *
from random import Random
from flint import dirichlet_char
from functools import lru_cache
sys.path.insert(0,str(Path("../gas_choice").resolve()))
from instrument import basis,abc,tail,N
ctx.prec=512
# Bank coordinates z=s+(1-b)/2+i*t/6, in standard Dirichlet normalization.
items=[
 (1,[(11,2,2)]),(1,[(11,3,2)]),
 (0,[(13,4,-3)]),(2,[(17,3,0)]),
 (1,[(7,2,4),(19,2,-2)]),(0,[(11,4,1),(23,5,5)]),
 (2,[(7,3,-2),(13,3,2),(17,2,4)]),(1,[(11,2,3),(19,4,-1),(23,3,-5)]),
 (2,52),(0,58),(1,64),(1,"depleted"),(1,"mixed")]
left=list(range(len(items)))
right=left.copy()
rng=Random(822471)
rng.shuffle(left)
rng.shuffle(right)
@lru_cache(None)
def coeffs(q,j):
    chi=dirichlet_char(q,j)
    need(chi.is_primitive(),"primitive")
    return [chi(n) for n in range(1,q)]
def hurwitz(q,j,z,rev):
    a=coeffs(q,j)
    return C(q)**(-z)*sum((u.conjugate() if rev else u)*z.zeta(C(n)/q) for n,u in enumerate(a,1))
@lru_cache(None)
def form(k):
    return basis(k,abc,N)[0]
def cusp(k,z):
    w=k-z
    g=form(k)
    tau=2*R.pi()
    value=C(0)
    for n in range(1,N+1):
        x=C(n*tau)
        value+=g[n]*(x.gamma_upper(z)*x**(-z)+(-1)**(k//2)*x.gamma_upper(w)*x**(-w))
    return C(tau)**z/z.gamma()*(value+C(R(0,tail),R(0,tail)))
def value(i,s,rev=False):
    b,data=items[i]
    z=s+R(1-b)/2
    if isinstance(data,int):
        return cusp(data,z+R(data-1)/2)
    if data=="mixed":
        return hurwitz(11,2,z,rev)+hurwitz(11,4,z,rev)
    if data=="depleted":
        # Remove the factor at 2 from a character product of degree one.
        u=coeffs(13,2)[1]
        return hurwitz(13,2,z,rev)*(1-(u.conjugate() if rev else u)*C(2)**(-z))
    a=C(1)
    for q,j,t in data:
        a*=hurwitz(q,j,z+C(0,R(-t if rev else t)/6),rev)
    return a
def bank(indices,xs,rev):
    return [[ [pack(value(i,pos(x,-t if rev else t),rev)) for x in xs] for t in levels] for i in indices]
if __name__=="__main__":
    if "new" in sys.argv:
        save("new",[[pack(value(i,z)) for z in targets] for i in left])
    else:
        save("banks",dict(a=bank(left,high,False),b=bank(right,low,True)))
        save("labels",dict(left=left,right=right))
    print("source ok",flush=True)
