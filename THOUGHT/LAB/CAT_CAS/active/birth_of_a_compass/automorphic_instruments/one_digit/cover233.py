"""Find integer alternatives that share a common transcript for any three absolute angles.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cover233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

from itertools import combinations
import numpy as np
from budget229 import representatives
from peel227 import HERE,digest,encoded,mode,need,save
import json
import warnings
from scipy.optimize import linprog,OptimizeWarning

N=158
A=30001
STEP=10**6
M=np.arange(-N,N+1)

def model(h):
    p=np.array([complex(a,b) for a,b in representatives(h) if b and a>1])
    z=np.exp((-6+.05j)*np.log(abs(p))+4j*np.outer(M,np.angle(p)))
    w=z/(1+z*z)
    return w.real*1e6,(w*w).real*5e5

LIB={h:model(h) for h in (5,8,12)}

def mixed(V,mask):
    a=V[:,1:].copy()
    a[:,0]*=.05
    a[:,1:]*=2
    b=-.030001*V[:,0]
    W=np.column_stack([a,mask==0,mask==1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        fit=linprog(np.r_[np.zeros(W.shape[1]),1.],A_ub=np.column_stack([np.r_[W,-W],-np.ones(14)]),b_ub=np.r_[b,-b],bounds=[(-1,1)]*a.shape[1]+[(None,None)]*2+[(0,None)],method='highs-ds',options={'threads':1,'parallel':False})
    if not fit.success:raise Exception(fit.message)
    return np.r_[.030001,.05*fit.x[0],fit.x[1:-3]*2]

def construct(t,h,odd_only=False):
    L,D=LIB[h]
    m=np.array((0,*t,*[-i for i in t]))
    V=L[m+N]
    u=m%2
    def attempt(x,name):
        x=np.rint(x*STEP).astype(np.int64)
        a=L@x/STEP
        b=D@(x/STEP)**2
        passed=np.ones(len(M),dtype=bool)
        for row in (a+b,-a+b):
            for e in (0,1):
                y=row[N+m[u==e]]
                off=.5*(max(y)+min(y))
                passed[M%2==e]&=abs(row[M%2==e]-off)<9.95
        if passed[m+N].all():
            return np.flatnonzero(passed[N:]&passed[N::-1])[1:],name,x
    Y=V[1:4,::2]-V[1:4,1::2]
    for prop in (8.,14.,3.):
        H=2*Y[:,1:]
        c=-.030001*Y[:,0]
        d=H.T@np.linalg.solve(H@H.T+np.eye(3)*prop**2,c)
        v=np.r_[.030001,2*np.clip(d,-1,1)]
        obj=attempt(np.column_stack((v,-v)).ravel(),"odd")
        if obj:return obj
    if odd_only:
        return
    V=V.copy()
    for j in (0,1): V[u==j]-=V[u==j].mean(axis=0)
    H=V[:,1:].copy()
    H[:,0]*=.05
    H[:,1:]*=2
    c=-.030001*V[:,0]
    y=np.zeros(H.shape[1])
    free=np.ones(len(y))
    for _ in range(14):
        mat=H*free
        v=y+mat.T@np.linalg.solve(mat@mat.T+np.eye(7)*5**2,c-H@y)
        z=np.clip(v,-1,1)
        if max(abs(H@z-c))<11:
            obj=attempt(np.r_[.030001,.05*z[0],2*z[1:]],"mix")
            if obj:return obj
        i=np.argmax(abs(v*free))
        y[i]=z[i]
        free[i]=0
    if h==12:
        return attempt(mixed(V,u),"lp")

def generate():
    # A bit k represents an uncovered triple i<j<k. Three even
    # indices alone cannot separate the ramified factor from gain.
    holes=[[sum(1<<k for k in range(j+1,N+1) if (i|j|k)%2)
            for j in range(N+1)] for i in range(N+1)]
    rows=[]
    for phase in ("odd","all"):
        for i in range(1,N-1):
            for j in range(i+1,N):
                mask=holes[i][j]
                while mask:
                    k=mask.bit_length()-1
                    obj=None
                    for h in ((8,) if phase=="odd" else (5,8,12)):
                        obj=construct((i,j,k),h,phase=="odd")
                        if obj:
                            break
                    if not obj:
                        need(phase=="odd","No witness for "+str((i,j,k)))
                        mask &= ~(1<<k)
                        continue
                    vals,kind,x=obj
                    remove=~sum(1<<int(a) for a in vals)
                    # The actual certificate stores only seed indices and
                    # integer weights. The independent checker derives coverage.
                    params=x[::2] if kind=="odd" else x
                    rows.append([i,j,k,h,kind,*params[1:].tolist()])
                    for u,v in combinations(vals.tolist(),2):
                        holes[u][v]&=remove
                    mask &= remove
        print(phase,len(rows),sum(holes[i][j].bit_count()
              for i,j in combinations(range(1,N+1),2)),flush=True)
    return rows


def run(write):
    src={s:digest((HERE/s).read_bytes()) for s in ("cover233.py","budget229.py","peel227.py")}
    rows=generate()
    payload=json.dumps(dict(inputs=src,scale=STEP,first=A,rows=rows),
                       separators=(',',':'),sort_keys=True).replace('],[','],\n[').encode()+b'\n'
    save("cover233.json",payload,write)
    print(len(payload),digest(payload))


if __name__=="__main__":
    run(mode())
