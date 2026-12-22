"""Detect the first coherent return from the dyadic train alone.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an arithmetic field and recover the prime actions missing from one nonprincipal theta wave
OFF-FRAME: quadratic ideals, Fourier-shell access, a fixed real angular normalization and an odd order at two
"""
from base import *
r=int(sys.argv[1])
guard([f"observed{r}"],f"decision{r}")
def read_one(row):
    def extract(n,m):
        x=R(n,1)*m/10**6
        v=x.unique_fmpz()
        need(v is not None,"insufficient precision")
        return int(v)
    first=extract(row[0],1)
    h=first.bit_length()-1
    need(h>=1 and first==2**h,"initial shell")
    for l in range(2,len(row)+1,2):
        if abs(row[l-1])<=1:
            continue
        H=l+1
        a=extract(row[l-1],2**(h+1))
        b=2**(h*H+1)
        v=b*b-a*a
        need(v>0 and a%2,"return trace")
        i=2
        while i*i<=v:
            while v%(i*i)==0:
                v//=i*i
            i+=1
        need(v>=23 and v%8==7 and prime(v),"outside family")
        return dict(h=h,H=H,D=v,num=a,den=b,stop=l)
    return None
laws=list(map(read_one,load(f"observed{r}")))
req=[i for i,x in enumerate(laws) if x is None]
print("through",r,"need more",len(req),"laws",[(t["D"],t["h"],t["H"]) if t else None for t in laws])
save(f"decision{r}",dict(laws=laws,request=req))
