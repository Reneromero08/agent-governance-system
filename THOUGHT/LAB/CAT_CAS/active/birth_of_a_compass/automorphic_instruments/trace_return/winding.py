"""Count central nonvanishings in the opposite symbol sector via the winding path.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer hidden dimension, reflection and product laws from anonymous trace waves
OFF-FRAME: prime level newspace, small integer weight, real self-adjoint actions, full trace and bounded Fourier tail
"""
from common import *
class Plus:
    def __init__(self,N):
        self.N=N
        inv=[0]+[pow(i,-1,N) for i in range(1,N)]
        self.index=lambda c,d: (d*inv[c%N])%N if c%N else N
        rows=[]
        for j in range(N+1):
            c,d=(1,j) if j<N else (0,1)
            for group in [[(1,d,-c)],[(1,c+d,-c),(1,-d,c+d)],[(-1,c,-d)]]:
                row=[0]*(N+1)
                row[j]=1
                for s,u,v in group:
                    row[self.index(u,v)]+=s
                rows.append(row)
        A,n=Mat(rows).rref()
        piv=[next(j for j in range(N+1) if A[i,j]) for i in range(n)]
        self.basis=[j for j in range(N+1) if j not in piv]
        self.project=Mat([[-A[piv.index(i),j] if i in piv else int(i==j)
                           for j in self.basis] for i in range(N+1)])
        need(Mat(rows)*self.project==Mat(len(rows),len(self.basis)),"plus relations")
        self.bound=Mat([[int(j==N)-int(j==0)] for j in self.basis])
        need(self.project*self.bound==Mat([[int(j==N)-int(j==0)] for j in range(N+1)]),"boundary")
    def action(self,n):
        # Merel's implementation in verify.py uses (1,j), which does
        # not include the infinity basis vector (0,1). Use all symbols.
        rows=[[0]*(self.N+1) for _ in self.basis]
        for a in range(1,n+1):
            for u in range(1,a+1):
                for v in range(1,n//a+1):
                    c,rem=divmod(n-a*v,u)
                    if rem:
                        continue
                    b,d=a-u,c+v
                    for j,row in zip(self.basis,rows):
                        x,y=(1,j) if j<self.N else (0,1)
                        row[self.index(x*a+y*c,x*b+y*d)]+=1
        M=Mat(rows)*self.project
        need(M*self.bound==sum(k for k in range(1,n+1) if not n%k)*self.bound,"Eisenstein")
        return M
def rank(N):
    space=Plus(N)
    d=len(space.basis)-1
    e=Mat([space.project.tolist()[N]])
    M=[space.action(n) for n in U]
    w=e*(M[1]-3*eye(d+1))
    need((e*space.bound)[0,0]==1 and not (w*space.bound)[0,0],"cuspidal")
    circle=Mat([(w*t).entries() for t in M])
    # Verify the 17 operators span on the boundary kernel.
    kernel=Mat([row for row,z in zip(eye(d+1).tolist(),space.bound.entries()) if not z])
    need(kernel.nrows()==d and (kernel*space.bound)==Mat(d,1),"kernel")
    need(Mat([(kernel*t).entries() for t in M]).rank()==d,"full")
    return dict(N=N,dim=d,nonzero=circle.rank(),zero=d-circle.rank())
if __name__=="__main__":
    rows=[rank(n) for n in load("key")]
    results=load("sealed")
    for r,t in zip(rows,results,strict=True):
        need(r["dim"]==t["d"] and r["zero"]>=t["minus"],"sign failed")
        print(r,t["minus"])
    save("winding",rows)
