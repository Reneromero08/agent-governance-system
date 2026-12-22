"""Search all signed three-term homogeneous quadratic laws on detected supports.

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
guard(["heard"],"laws")
A=coeff(load("heard"))
S=[tuple(q for q,v in row.items() if not v.contains(0)) for row in A]
def fit(i,j,k):
    # Monomials in ascending slot order. Remove overall sign only.
    F=[]
    for q in S[i]:
        a,b,c=[A[p][q] for p in (i,j,k)]
        F.append((a*a,b*b,c*c,a*b,a*c,b*c))
    out=[]
    for x,y,z in combinations(range(6),3):
        for l,r in product([-1,1],repeat=2):
            if all((f[x]+l*f[y]+r*f[z]).contains(0) for f in F):
                out.append([[x,1],[y,l],[z,r]])
    return out
def orient(ids,word):
    sq=[j for j,l in word if j<3]
    mix=[j for j,l in word if j>=3]
    if len(sq)!=2 or len(mix)!=1:
        return
    edge=[(0,1),(0,2),(1,2)][mix[0]-3]
    a=set(edge)&set(sq)
    if len(a)!=1:
        return
    x=a.pop()
    y=next(i for i in sq if i!=x)
    z=next(i for i in edge if i!=x)
    sg=dict(word)
    if sg[x]==sg[mix[0]]==-sg[y]:
        return [ids[x],ids[y],ids[z]]
cases=[]
fits=[]
for ids in combinations(range(len(A)),3):
    i,j,k=ids
    if not S[i]==S[j]==S[k] or len(S[i])<3:
        continue
    cases.append(list(ids))
    for law in fit(*ids):
        fits.append(dict(ids=list(ids),law=law,order=orient(ids,law)))
save("laws",dict(supports=[list(s) for s in S],triples=cases,accepted=fits))
print("all support signatures",sorted(set(S)))
print("triples",len(cases),"laws",len(fits),"oriented",sum(bool(f["order"]) for f in fits))
