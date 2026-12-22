"""Unseal after predictions. Check series, action matrices, alternatives, and rank.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate repeated prime action from the prime square coefficient on signed waves
OFF-FRAME: level one holomorphic ring, even bounded weight, exact scalar observations, supplied coprime factorization for interpretation
"""
from source import basis,series,weights
from design import *
from collections import Counter
from math import comb
key=load("key")
mixed=load("mixed")
singles=load("singles")
pred=load("predicted")
acts=load("actions")
calib=load("calibration")
need(len(set(map(tuple,key)))==len(key)==len(pred)==len(acts)==len(calib),"missing")
count=Counter()
m=max(test)
abc=series(m)
summary=[]
for k in weights:
    forms=basis(k,abc,m)
    d=len(forms)
    def columns(idx):
        return Mat([[g[i] for g in forms] for i in idx])
    ind=list(range(1,d+1))
    inv=columns(ind).inv()
    basis_rows=columns(B)
    ts=[]
    for p in P:
        ts.append(inv*Mat([[g[i*p]+(p**(k-1)*g[i//p] if i%p==0 else 0)
                            for g in forms] for i in ind]))
    for z,g in enumerate(forms):
        u=key.index([k,z+1])
        a=acts[u]
        expected=pred[u]
        need(mixed[u]==[int(g[n]) for n in cells] and singles[u]==[int(g[n]) for n in primes],"inputs")
        need(calib[u]==[int(g[n]) for n in cal],"calibration")
        need(expected["exponent"]==k-1 and a["d"]==d,"exponent or rank")
        need(expected["values"]==[int(g[n]) for n in test],"prediction")
        count["heldout"]+=len(test)
        count["zeroMass"]+=int(g[1]==0)
        count["waves"]+=1
        e=eye(d)
        x0=Mat([[int(i==z)] for i in range(d)])
        for p,t,v in zip(P,ts,a["moments"]):
            x=x0
            for row in v:
                need(ints((basis_rows*x).transpose())[0]==row,"action mismatch")
                x=t*x
                count["actionEntries"]+=len(B)
            # Solve the same unconstrained interpolation on untouched primes.
            pol=Mat([[g[p*p*j] for j in B]])
            J=a["J"]
            h=Mat([[row[j] for j in J] for row in v[:d]])
            co=Mat([[g[p*p*B[j]] for j in J]])*h.inv()
            need(co*Mat(v[:d])==pol and ints(co)[0]==[-p**(k-1),0,1]+[0]*(d-3),"free")
            count["free"]+=1
            count["blindAtUnit"]+=int(v[2][0]==g[p*p])
            count["rawAtAll"]+=int(Mat([v[2]])==pol)
            count["naiveAtUnit"]+=int(g[p]**2==g[p*p])
            count["wrongExponentAtAll"]+=int(Mat([v[2]])-p**k*Mat([v[0]])==pol)
            if p!=2:
                count["rawHeldoutContexts"]+=sum(int(y==g[p*p*b]) for y,b in zip(v[2],B))
                count["heldoutContexts"]+=len(B)
        for (s,t),u0 in zip(combinations(ts,2),a["cross"]):
            need((basis_rows*s*s*t*t*x0)[0,0]==u0,"cross moment")
            count["mixedActions"]+=1
    summary.append([k,d,d*len(test)])
# Second rank proof, over a small field. No scalar observations or Hecke relations.
mod=1000003
short=series(max(primes))
catalog={k:[[int(g[p])%mod for p in primes] for g in basis(k,short,max(primes))]
         for k in range(12,95,2) if k!=14}
def independent(rows):
    work={}
    for r in rows:
        for j,w in work.items():
            if r[j]:
                r=[(a-r[j]*b)%mod for a,b in zip(r,w)]
        need(any(r),"modular rank failure")
        j=next(i for i,a in enumerate(r) if a)
        inv=pow(r[j],-1,mod)
        work[j]=[a*inv%mod for a in r]
for l,r in combinations(catalog.values(),2):
    independent(l+r)
count["pairRanks"]=comb(len(catalog),2)
count["spaces"]=len(catalog)
count["dimensions"]=sum(map(len,catalog.values()))
# Counterexample at level 16. F=Delta, W16 swaps ends. D4=2^12 F(4z).
delta=abc[2]
def old(n,c):
    return int(delta[n])+(c*2**12*int(delta[n//4]) if n%4==0 else 0)+(2**24*int(delta[n//16]) if n%16==0 else 0)
need(all(old(n,0)==old(n,-2) for n in range(1,m+1) if n%4),"old shift")
counter=[old(4,c) for c in (0,-2)]
need(counter[0]-counter[1]==8192,"counterexample")
out=dict(counts=dict(count),panel=summary,modulus=mod,level16_a4=counter)
print(out)
save("audit",out)
