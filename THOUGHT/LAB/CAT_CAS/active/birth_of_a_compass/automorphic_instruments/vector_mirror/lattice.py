"""Forward generator. No inversion used for a sample.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
from core import *
def rep(i,j,p):
    return min((i%p,j%p),(-i%p,-j%p))
def roster(c,p,h):
    import secrets
    slots=sorted({rep(i,j,p) for i,j in product(range(p),repeat=2)})
    secrets.SystemRandom().shuffle(slots)
    return [c,p,h,slots]
class Lattice:
    def __init__(self,row,N):
        c,p,h,L=row
        self.size=len(L)
        d=8*c-1
        ids={tuple(q):i for i,q in enumerate(L)}
        self.h=h
        self.N=N
        self.zero=ids[0,0]
        self.c=c
        self.p=p
        self.table={}
        # z=(4x+y+i sqrt(d)y)/sqrt(8), Q=|z|^2.
        for y in range(isqrt(8*N//d)+1):
            m=isqrt(8*N-d*y*y)
            for x in range((-m-y+3)//4,(m-y)//4+1):
                if y==0 and x<=0:
                    continue
                q=2*x*x+x*y+c*y*y
                t=ids[rep(x,y,p)]
                a,b=4*x+y,y
                z,w=1,0
                for _ in range(2*h):
                    z,w=z*a-d*w*b,z*b+w*a
                # The full orbit sum divided by sqrt(orbit size).
                r,s=self.table.get((q,t),(0,0))
                self.table[q,t]=r+z,s+w
        self.lines=[]
        for (n,t),(r,s) in sorted(self.table.items()):
            mult=R(2) if t==self.zero else R(2).sqrt()
            self.lines.append((n,t,C(r,s*R(d).sqrt())*mult/8**h))
    def tail(self,y):
        m=self.N+1
        a=2*R.pi()*y.real
        rho=(-a).exp()*(R(m+1)/m)**(self.h+1)
        need(rho<1,"cut")
        return 16*m**(self.h+1)*(-a*m).exp()/(1-rho)
    def wave(self,y):
        y=C(y)
        e=self.tail(y)
        x=(-2*R.pi()*y).exp()
        v=C(1)
        a=[C(0) for _ in range(self.size)]
        n=0
        for q,j,w in self.lines:
            while n<q:
                v*=x
                n+=1
                if n%32==0:
                    v=(-2*R.pi()*y*n).exp()
            a[j]+=w*v
        b=R(0,e.upper())
        return [z+C(b,b) for z in a]
    def send(self,y,d):
        return [encode(z,d) for z in self.wave(y)]
