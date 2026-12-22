"""Private source. Euler logarithms, with all higher terms paid for.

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
import secrets
def draw():
    rng=secrets.SystemRandom()
    rows=[]
    for d in (19,43,67,163):
        for m,h in ((rng.choice([5,7,8]),1),(rng.choice([11,13,14,15]),2)):
            rows.extend([[d,m,h,k] for k in (1,2,3)])
        rows.append([d,16,3,1])
    rng.shuffle(rows)
    return rows
@lru_cache(None)
def prime(q):
    return all(q%j for j in range(2,isqrt(q)+1))
@lru_cache(None)
def table(d):
    out={}
    for q in range(2,N+1):
        if not prime(q) or q==d:
            continue
        a=next((isqrt(4*q-d*j*j) for j in range(1,isqrt(4*q//d)+1)
                if isqrt(4*q-d*j*j)**2==4*q-d*j*j),None)
        if a is None:
            continue
        u=R(a*a)/q-2
        power=1
        while q**power<=N:
            out[q**power]=(u,power)
            power+=1
    return out
@lru_cache(None)
def weights(d,j):
    res={}
    for n,(u,k) in table(d).items():
        # Unit root trace at p is u. For large orders use the angle to avoid
        # overestimating the rounding interval of a long recurrence.
        res[n]=2*((u/2).acos()*(j*k)).cos()/k
    return res
def column(row):
    d,m,h,k=row
    a=weights(d,m+k*h)
    b=weights(d,m-k*h)
    return {n:(v-b[n])/R(n)**12 for n,v in a.items()}
def make(rows):
    cols=list(map(column,rows))
    grid=sorted(set().union(*(set(c) for c in cols)))
    mat=arb_mat([[c.get(n,0) for c in cols] for n in grid])
    freq=[C(0,-R(n).log()).exp() for n in grid]
    ph=[C(1)]*len(freq)
    output=[[] for _ in rows]
    tail=R(4)/(11*N**11)
    S=10**32
    for t0 in range(0,2561,48):
        seq=[]
        for _ in range(t0,min(2561,t0+48)):
            seq.extend([[z.real for z in ph],[z.imag for z in ph]])
            ph=[x*y for x,y in zip(ph,freq)]
            if (2*(_+1))%128==0:
                ph=[C(0,-R(n).log()*(_+1)).exp() for n in grid]
        vals=arb_mat(seq)*mat
        for j,dest in enumerate(output):
            for i in range(len(seq)):
                v=S*vals[i,j]
                num=int((v.mid()+R(".5")).floor().unique_fmpz())
                need(abs(v-num)+S*tail<1,"uncertified rounding")
                dest.append(num)
    return dict(sigma=12,step=1,scale=S,error=1,samples=output)
N=1024
key=load("key") if "--check" in sys.argv else draw()
save("key",key)
tape=make(key)
save("gas",tape)
print("tape",len(key),len(tape["samples"][0])//2,"samples each")
