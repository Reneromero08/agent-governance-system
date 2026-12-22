"""Continued-fraction path images on the negative real involution space.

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
class Space:
    def __init__(self,N):
        self.N=N
        need(gcdprime(N)==N,"prime level")
        inv=[0]+[pow(i,-1,N) for i in range(1,N)]
        def index(x,y):
            if not x%N:
                need(y%N,"imprimitive")
                return N
            return y*inv[x%N]%N
        self.index=index
        relations=[]
        for j in range(N+1):
            x,y=(1,j) if j<N else (0,1)
            for group in (((y,-x),),((x+y,-x),(y,-x-y)),((-x,y),)):
                row=[0]*(N+1)
                row[j]=1
                for a,b in group:
                    row[index(a,b)]+=1
                relations.append(row)
        A,r=Mat(relations).rref()
        pivots=[next(j for j in range(N+1) if A[i,j]) for i in range(r)]
        free=[j for j in range(N+1) if j not in pivots]
        need(all(0<j<N for j in free),"basis")
        self.basis=free
        self.d=len(free)
        self.project=Mat([[-A[pivots.index(j),h] if j in pivots else int(j==h)
                           for h in free] for j in range(N+1)])
        need(Mat(relations)*self.project==Mat(len(relations),self.d),"relations")

    def path(self,row,num,den,sign):
        # The path from infinity to num/den. Consecutive convergents
        # have determinant -1,+1,... with the new convergent first.
        old,now,s=1,0,-1
        while den:
            z,u=divmod(num,den)
            old,now=now,z*now+old
            row[self.index(now,s*old)]+=sign
            s=-s
            num,den=den,u

    def op(self,n):
        # Lift (1:t) by [0,-1;1,t]. Endpoints -1/t, 0.
        N=self.N
        rows=[[0]*(N+1) for t in self.basis]
        for a in range(1,n+1):
            if n%a or a%N==0:
                continue
            d=n//a
            for b in range(d):
                for t,row in zip(self.basis,rows):
                    self.path(row,b*t-a,d*t,-1)
                    self.path(row,b,d,1)
        return Mat(rows)*self.project
    def fricke(self):
        rows=[[0]*(self.N+1) for t in self.basis]
        for row,t in zip(rows,self.basis):
            self.path(row,t,self.N,-1)
        return Mat(rows)*self.project

def family(s):
    @lru_cache(None)
    def T(n):
        if n==1:
            return eye(s.d)
        p=gcdprime(n)
        if p==n:
            return s.op(n)
        v=T(p)*T(n//p)
        if n%(p*p)==0 and p!=s.N:
            v-=p*T(n//(p*p))
        return v
    return T
def waves(T,d,t):
    # Direct upper half-plane Fourier series, no Fricke transformation.
    x=(-2*arb.pi()/t).exp()
    total=arb_mat(d,d)
    z=arb(1)
    for n in range(1,411):
        z*=x
        total+=arb_mat(T(n))*z
    return [quant(trace(arb_mat(T(i))*total)/d) for i in U]
