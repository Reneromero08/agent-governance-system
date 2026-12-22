"""Post-test theorem. Check the first fourteen primes at the dimension bound.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate repeated prime action from the prime square coefficient on signed waves
OFF-FRAME: level one holomorphic ring, even bounded weight, exact scalar observations, supplied coprime factorization for interpretation
"""
from source import series,basis
from design import *
from flint import fmpz_mat as Z
obs=primes[:14]
abc=series(max(obs))
catalog={k:basis(k,abc,max(obs)) for k in range(12,95,2) if k!=14}
def mat(f,idx):
    return Z([[g[n] for g in f] for n in idx])
ranks=[]
for l,r in combinations(catalog,2):
    f=catalog[l]+catalog[r]
    d=mat(f,obs).rank()
    need(d==len(f),"joint rank")
    ranks.append([l,r,d])
# Exact indistinguishable pair, allowing completely arbitrary mixtures.
f,h=catalog[88],catalog[94]
w=mat(f+h,obs[:13])
v,d=w.nullspace()
need(d==1 and mat(f,obs[:13]).rank()==mat(h,obs[:13]).rank()==7,"13")
x=Mat([[v[i,0]] for i in range(7)])
y=Mat([[-v[i,0]] for i in range(7,14)])
a=Mat(mat(f,obs))*x
b=Mat(mat(h,obs))*y
need(a.tolist()[:13]==b.tolist()[:13] and a[13,0]!=b[13,0],"collision")
out=dict(observed=obs,pairs=ranks,k88=ints(x),k94=ints(y),left=ints(a),right=ints(b))
save("minimum",out)
print(obs,len(ranks),"pairs and explicit 13-prime tie")
