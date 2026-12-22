"""Open inverse predictions and test each edge against the rational orbit split.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the trace geometry from one spatial wave and actively split genuine oldforms
OFF-FRAME: normalized equal trace, bounded dimension and level, divisor law family, rational commuting involutions
"""
from shared import *
from infer import gram,algebra
def check(m,row):
    B=m["basis"]
    g=gram([Q(0)]+list(map(Q,row)),m["e"])
    R=Mat([[g(i,j) for j in B] for i in B]).inv()
    M,H,_=algebra(None,g,B,m["e"])
    def parity(labels):
        v=R*Mat([[Q(labels[j-1])] for j in B])
        S=sum((coef*M[j] for j,coef in zip(B,v.entries())),0*H[0])
        sig=[int(trace(S*h)/trace(h)) for h in H]
        need(all(S*h==a*h and abs(a)==1 for a,h in zip(sig,H)),"sign")
        return sig
    E=parity(m["root"])
    return [E.count(1),E.count(-1)],[parity(o["signed"]) for o in m["options"]]
if __name__=="__main__":
    data=load("model")
    truth=[check(m,r) for m,r in zip(data,load("prefix"),strict=True)]
    out=[]
    for (i,ids),guess in zip(load("shuffle"),load("graphs"),strict=True):
        m=data[i]
        primes=set(m["options"][j]["r"] for j in ids)
        need(len(primes)==1,"group")
        r=primes.pop()
        counts,sign=truth[i]
        expected=[[k,j] for k,j in combinations(range(len(ids)),2)
                  if sum(x!=y for x,y in zip(sign[ids[k]],sign[ids[j]]))==1]
        success=guess["candidates"]==[r] and guess.get("edges")==expected and list(map(len,guess["spans"]))==counts
        out.append(dict(n=m["N"],r=r,counts=counts,vertices=len(ids),edges=len(expected),success=success))
    print(sum(t["success"] for t in out),"of",len(out),"correct",
          sum(t["edges"] for t in out),"edges")
    print(sorted((t["n"],t["counts"]) for t in out if t["r"]==sizes[0]))
    save("comparison",out)
