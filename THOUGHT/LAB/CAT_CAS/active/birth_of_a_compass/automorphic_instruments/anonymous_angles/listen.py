"""Recover spectral coefficients from raw samples. No arithmetic family access.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model
"""
from common_a import *
guard(["gas"],"heard")
tape=load("gas")
sigma=tape["sigma"]
scale=tape["scale"]
xs=tape["samples"]
need(tape["step"]==1 and all(len(row)==5122 for row in xs),"grid")
Y=arb_mat(xs).transpose()
m=321
k=16
J=(m-1)*k//2
poly=fmpz_poly([1]*m)**k
weights=[R(poly[J+j])*(2 if j else 1)/m**k for j in range(J+1)]
need(sum(weights).contains(1),"normalized")
def charge(q):
    b=R(4)/((sigma-1)*1024**(sigma-1))
    for n in range(2,1025):
        if q==n:
            continue
        a=(R(q)/n).log()/2
        b+=4*abs((a*m).sin()/(m*a.sin()))**k/n**sigma
    return (b+R(2).sqrt()*tape["error"]/scale)*q**sigma
def extract(q):
    s=R(q).log()
    bases=[]
    for t,w in enumerate(weights):
        z=C(0,t*s).exp()*w
        bases.extend([z.real,-z.imag])
    y=arb_mat([bases])*Y
    b=charge(q)
    return [widen(y[0,j]*q**sigma/scale,b) for j in range(len(xs))],b
rows=[{} for _ in xs]
bounds={}
for q in range(2,48):
    vals,b=extract(q)
    bounds[str(q)]=put(b)
    for row,v in zip(rows,vals):
        row[str(q)]=put(v)
save("heard",dict(coeff=rows,fees=bounds))
print("positions",len(bounds),"largest charge",max(map(R,bounds.values())).str(8))
