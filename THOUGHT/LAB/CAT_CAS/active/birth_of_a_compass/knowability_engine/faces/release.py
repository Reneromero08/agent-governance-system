"""Sealed release of noisy coefficient packets and private calibration.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from hashlib import sha256
from fractions import Fraction as F
from random import Random
from math import isqrt
import sys
import numpy as np
from flint import fmpz_mat
from source import arithmetic,primes,M
from ledger23 import need,read,save,pin,S,T,E

Q=1<<48


def calibration(V):
    # Exact defect including a four-unit outward bound on each source entry.
    m,n=V.shape
    L=np.rint(np.linalg.pinv(V.astype(float)/S)*Q).astype(np.int64)
    R=(fmpz_mat(L.tolist())*fmpz_mat(V.tolist())).tolist()
    row=max(sum(abs(x) for x in w) for w in L.tolist())
    d2=sum((abs(R[i][j]-int(i==j)*S*Q)+4*row)**2 for i in range(n) for j in range(n))
    d=F(isqrt(d2)+1,S*Q)
    f=F(isqrt(sum(x*x for w in L.tolist() for x in w))+1,Q)
    s=max(F(0),1-d)/f
    return dict(inverse=L.tolist(),defect=str(d),least=str(s),row=str(F(row,Q)),norm=str(f))


def generate(p,cols,logs):
    rng=Random(230023+p)
    n=cols.shape[-1]
    specs=[]
    for k in (1,2,3,6,16,32,64,n-1,n):
        support=rng.sample(range(n),k)
        specs.append((f"k{k}",support,[rng.randint(1,3) for _ in support]))
    eight=rng.sample(range(logs[0]["n"]),8)
    specs.extend([("flat",eight,[1]*8),("peaked",eight,[21]+[1]*7)])
    jobs=[]
    def noise():
        z=np.array(rng.choices((-5,5),k=M*M),dtype=np.int64).reshape(M,M)
        z[0,0]=0
        return z
    for label,ids,w in specs:
        total=sum(w)
        need(total<=512 and min(w)*512>=total,"weight promise")
        weights=np.zeros(n,dtype=np.int64)
        weights[ids]=w
        # Integer sum is bounded by 512*S. Ratio to grid is a power of two.
        z=cols@weights
        div=total*(S//T)
        ref=(z+div//2)//div
        y=ref+noise()
        need(max(abs(z-div*y).ravel())+4*total<=(E-1)*div,"strict slack")
        item=dict(kind="valid",label=label,ids=ids,w=w)
        jobs.append((y,item))
        if label in ("k1","flat"):
            new=next(i for i in range(n) if i not in ids)
            jobs.append((y.copy(),dict(kind="twin",label=label,ids=ids+[new],
                                      w=[a*((1<<41)-1) for a in w]+[total])))
        if label in ("k3","flat","k32"):
            # Same marginals, two independent latent choices for the factors.
            outer=np.outer(z[:,0].astype(object),z[0,:].astype(object))
            denom=div*total*S
            product=((outer+denom//2)//denom).astype(np.int64)
            jobs.append((product+noise(),dict(item,kind="independent")))
            wrong=ref.copy()
            wrong[1:,1:]=np.roll(wrong[1:,1:],1,axis=0)
            jobs.append((wrong+noise(),dict(item,kind="shifted")))
    rng.shuffle(jobs)
    return jobs


def capture(emit):
    meta=[]
    truth=[]
    for p,cols,logs in arithmetic():
        U=cols[:,0,:]
        V=cols[0,:,:]
        left=calibration(U)
        right=calibration(V)
        gap=F(left["least"])*F(right["least"])/512
        ids=[]
        recipes=[]
        for y,key in generate(p,cols,logs):
            payload=y.astype("<i8").tobytes()
            ids.append(sha256(payload).hexdigest())
            recipes.append(key)
            if emit:
                sys.stdout.buffer.write(payload)
        meta.append(dict(n=cols.shape[-1],gap=str(gap),digests=ids))
        truth.append(dict(logs=logs,recipes=recipes,left=left,right=right))
        if not emit:
            print(p,len(ids),"separation bound",float(gap),"response error",M*E/T,flush=True)
    data=dict(panels=meta,side=M,scale=T,error=E)
    if emit:
        need(data==read("public"),"capture mismatch")
    else:
        save("public",data)
        save("private",dict(panels=truth,primes=primes(),key=pin("../entropy/menu_key.json"),
                            capture=pin("public.json"),source=pin("source.py"),code=pin("release.py")))
        print(pin("public.json"))


if __name__=="__main__":
    capture(sys.argv[1:]==["--emit"])
