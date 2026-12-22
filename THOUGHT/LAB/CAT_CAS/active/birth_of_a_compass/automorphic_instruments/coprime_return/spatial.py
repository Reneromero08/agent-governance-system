"""Global observer. Prime samples only. Independent cusp basis.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate repeated prime action from the prime square coefficient on signed waves
OFF-FRAME: level one holomorphic ring, even bounded weight, exact scalar observations, supplied coprime factorization for interpretation
"""
from design import *
from flint import fmpz_mat as Z,fmpz_poly as F
guard(["singles"],"calibration")
m=max(cal)+1
def eis(power,c):
    return F([1]+[c*sum(i**power for i in range(1,n+1) if n%i==0) for n in range(1,m)])
e=eis(3,240)
f=eis(5,-504)
diff=e**3-f**2
delta=F([int(diff[n])//1728 for n in range(m)])
need(all(delta[i]*1728==diff[i] for i in range(m)),"discriminant")
spaces={}
for k in range(12,95,2):
    g=[delta.mul_low(e.pow_trunc(a,m),m).mul_low(f.pow_trunc(b,m),m)
       for a in range(k//4+1) for b in range(k//6+1) if 4*a+6*b==k-12]
    if g:
        spaces[k]=g
def restrict(g,idx):
    return [[v[n] for v in g] for n in idx]
for f1,f2 in combinations(spaces.values(),2):
    need(Z(restrict(f1+f2,primes)).rank()==len(f1+f2),"joint degeneracy")
# Precompute maps. Do not expose inferred weight or coordinates to the other observer.
maps=[]
for g in spaces.values():
    h=Mat(restrict(g,primes))
    ii=piv(h.transpose())
    inv=Mat(restrict(g,[primes[i] for i in ii])).inv()
    maps.append((ii,h*inv,Mat(restrict(g,cal))*inv))
def read(row):
    out=[]
    need(any(row),"zero")
    for ii,h,c in maps:
        x=Mat([[row[i]] for i in ii])
        if h*x==Mat([row]).transpose():
            out.append(ints((c*x).transpose())[0])
    need(len(out)==1,"not unique")
    return out[0]
save("calibration",[read(row) for row in load("singles")])
print(len(maps),"spaces",len(maps)*(len(maps)-1)//2,"pairwise injections")
