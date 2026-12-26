"""Build simultaneous field duals. No access to the challenge generator.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from hashlib import sha256
from math import isqrt
from pathlib import Path
import json
import sys
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"conductor"))
from bank import mass,forms
N=12288
C=1<<40
S=1<<44
FIELDS=json.loads((HERE.parent/"mass/schedule.json").read_text())["fields"]


def check(ok,detail):
    if not ok:
        raise ValueError(detail)


def digest(x):
    return sha256(np.asarray(x,dtype="<i8").tobytes()).hexdigest()


def save(name,data):
    text=json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"
    path=HERE/(name+".json")
    if sys.argv[1:]==["--record"]:
        with path.open("x") as out:
            out.write(text)
    elif sys.argv[1:]!=["--check"] or path.read_text()!=text:
        raise ValueError(name+" drift")


def load(name):
    return json.loads((HERE/(name+".json")).read_text())


def hits(f):
    a,b,c=f
    d=4*a*c-b*b
    for y in range(1+isqrt(4*a*N//d)):
        radius=isqrt(4*a*N-d*y*y)
        left=1 if y==0 else -((radius+b*y)//(2*a))
        for x in range(left,(radius-b*y)//(2*a)+1):
            yield (a*x+b*y)*x+c*y*y-1


def columns():
    labels,indices,ptr=[],[],[0]
    for j,d in enumerate(FIELDS):
        fs=forms(d)
        check(list(hits(fs[0]))==[k*k-1 for k in range(1,isqrt(N)+1)],"common principal")
        for f in fs[1:]:
            labels.append((j,f))
            indices.extend(hits(f))
            ptr.append(len(indices))
    data=sparse.csc_matrix((np.ones(len(indices),dtype=np.int64),indices,ptr),
                           shape=(N,len(labels)))
    data.sum_duplicates()
    data.sort_indices()
    check(data.indices.min()>=0 and data.indices.max()<N,"column range")
    return labels,data


def solve(labels,m):
    k=len(labels)
    # Deliberately no dense (N x k) array. Budget for a Gram and its factor.
    check(24*k*k+200_000_000 < 1_600_000_000,"memory budget")
    b=np.zeros((k,len(FIELDS)))
    b[np.arange(k),[j for j,_ in labels]]=1
    w=(N/np.maximum(np.arange(1,N+1),N//8))**1.25
    weighted=m.multiply(w[:,None]).tocsc()
    gram=(weighted.T@weighted).toarray(order="F")
    gram.flat[::k+1]+=2.0**-26
    factor=cho_factor(gram,lower=True,overwrite_a=True)
    sol=cho_solve(factor,b)
    values=(weighted@sol)*w[:,None]
    check(np.isfinite(values).all() and np.max(np.abs(values))<128,"dual range")
    return np.rint(values*C).astype(np.int64)


def certify(labels,m,words):
    # Exact dot products after rounding. Each column's positive row sum
    # under this bound cannot overflow int64 in any accumulation order.
    big=int(m.sum(axis=0).max())*int(np.max(np.abs(words)))+C
    check(big < 2**62,"dot overflow")
    residual=m.T@words
    ix=np.array([j for j,f in labels])
    residual[np.arange(len(labels)),ix]-=C
    masks=sparse.csr_matrix(([mass(f) for j,f in labels],(ix,np.arange(len(labels)))),
                            shape=(len(FIELDS),len(labels)),dtype=np.int64)
    check(big*int(masks.sum(axis=1).max())<2**63,"class overflow")
    cost=(masks@np.abs(residual)).max(axis=0)
    # A single channel error vector, with norm <= 53/10^11. Round n^(5/4)
    # upward using two integer square roots at 20 fractional bits.
    scale=1<<20
    z=[isqrt(isqrt((n**5)*scale**4))+1 for n in range(1,N+1)]
    out=[]
    for j,d in enumerate(FIELDS):
        v=[abs(int(x))*b for x,b in zip(words[:,j],z)]
        gain=isqrt(sum(a*a for a in v))+1
        def limit(g):
            top=int(cost[j])*scale*10**11+53*g
            bot=C*scale*10**11
            return (top*10**12+bot-1)//bot
        out.append(dict(d=d,residual_units=int(cost[j]),gain_ceiling=1+gain//(C*scale),
                        joint_e12=limit(gain),separate_e12=limit(sum(v))))
    return out


def calibration():
    labels,mat=columns()
    words=solve(labels,mat)
    evidence=certify(labels,mat,words)
    peak=max(a["joint_e12"] for a in evidence)
    return words,dict(fields=len(FIELDS),n=N,columns=len(labels),incidences=int(mat.sum()),
            cells=int(mat.nnz),labels_sha256=digest([(d,*f) for d,f in labels]),
            dual_sha256=digest(words),certificate=evidence,peak_e12=peak,
            one_ppm=sum(r["joint_e12"]<=10**6 for r in evidence),
            small_change=sum(r["joint_e12"]*8192<10**12 for r in evidence))


if __name__=="__main__":
    words,doc=calibration()
    save("design",doc)
    print({k:v for k,v in doc.items() if k!="certificate"},flush=True)
