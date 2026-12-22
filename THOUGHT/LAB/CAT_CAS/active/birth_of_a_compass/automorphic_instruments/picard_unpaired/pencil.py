"""Independent count via disjoint generalized Gershgorin discs.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection partners and angular geometry without supplied pairings
OFF-FRAME: full Gaussian level, known norm dictionary, normalized Hecke laws, finite mixtures
"""
from codec import *

from bound import np,qr,acb_mat,reject

def isolated(h,k):
    def approx(a):
        return np.array([[complex(x) for x in r] for r in a.tolist()])
    def matrix(a):
        return acb_mat([[acb(complex(x)) for x in r] for r in a])
    H,K=map(approx,(h,k))
    _,T=np.linalg.eig(np.linalg.solve(H,K))
    X,Y=matrix(np.linalg.inv(H@T)),matrix(T)
    A,B=X*k*Y,X*h*Y
    discs=[]
    for i in range(len(H)):
        off=lambda m: sum(abs(m[i,j]) for j in range(len(H)) if j!=i)
        v=off(B)
        margin=abs(B[i,i])-v
        if not margin>0:
            return []
        c=(A[i,i]/B[i,i]).mid()
        rad=((abs(A[i,i]-c*B[i,i])+off(A)+abs(c)*v)/margin).upper()
        discs.append((c,rad))
    return [c+acb(arb(0,r),arb(0,r)) for i,(c,r) in enumerate(discs)
            if all(j==i or abs(c-d)>r+s for j,(d,s) in enumerate(discs))]

def test(row,first):
    raw=np.array(row,dtype=object).reshape(len(U),len(V),len(R),2,2)
    bad={}
    witnesses=0
    k=first["lower"]
    for axis,labels in enumerate((U,V,R)):
        t=np.moveaxis(raw,axis,0)
        h=np.array([[mid(z) for z in r] for r in t[0]])
        l,s,r=np.linalg.svd(h,full_matrices=False)
        I=qr(l[:,:k].T,pivoting=True,mode="economic")[2][:k]
        J=qr(r[:k],pivoting=True,mode="economic")[2][:k]
        def block(m):
            return acb_mat([[unrect(t[m,i,j]) for j in J] for i in I])
        H=block(0)
        need(not H.det().contains(0),"singular minor")
        for m,p in enumerate(labels[1:],1):
            roots=isolated(H,block(m))
            witnesses+=len(roots)
            for n in reject(p,roots):
                bad.setdefault(str(n),[]).append(p)
    return dict(k=k,isolated=witnesses,excluded=bad,
                survivors=[n for n in first["survivors"] if str(n) not in bad])

if __name__=="__main__":
    protect(["packet","bounded"],"pencils")
    record("pencils",[test(x,y) for x,y in zip(get("packet"),get("bounded"),strict=True)])
