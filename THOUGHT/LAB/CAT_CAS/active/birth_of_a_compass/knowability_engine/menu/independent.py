"""Independent split-theta and spatial checks of the entire public table.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from common import HERE,panels,read,pin,check,save,S
from math import isqrt
from collections import Counter
from flint import arb as R,acb as C,acb_mat,ctx
import sys
sys.path.insert(0,str(HERE.parent/"epstein"))
from panel import catos,derivative,invert
ctx.threads=1
ctx.prec=880
P=R.pi()


def grid(d):
    # Enumerate by (a,c), then solve for b. Use both signs for each vector.
    data=[]
    for a in range(1,isqrt(d//3)+1):
        for c in range(a,(d+a*a)//(4*a)+1):
            t=4*a*c-d
            if t>=0 and isqrt(t)**2==t:
                data.append((a,isqrt(t),c))
    return sorted(data)


def box(f,N):
    a,b,c=f
    u=isqrt(2*N//a)
    v=isqrt(2*N//c)
    raw=Counter(a*x*x+b*x*y+c*y*y for x in range(-u,u+1)
                for y in range(-v,v+1) if x or y)
    check(all(z%2==0 for z in raw.values()),"sign")
    return {i:z//2 for i,z in raw.items() if i<=N}


def theta(d,site,m):
    t=120*R(site)/m
    s=C(R(5)/4,t)
    scale=R(d).sqrt()/(2*P)
    N=int(((108+P*t/2)*scale).ceil().unique_fmpz())
    q=(-1/scale).exp()
    mul=1/(C(scale)**s*s.gamma())
    # Each coefficient of the difference has magnitude <= 2*n.
    rem=4*(scale+scale*scale/(N+1))*q**(N+1)/(1-q)*abs(mul)
    check(rem<R(2)**-94,"theta remainder")
    rows=[box(f,N) for f in grid(d)]
    entries={}
    for n in sorted(set().union(*rows)):
        x=C(n/scale)
        entries[n]=x**(-s)*x.gamma_upper(s)+x**(s-1)*x.gamma_upper(1-s)
    parts=[sum(entries[n]*a for n,a in counts.items()) for counts in rows]
    return [(parts[0]-p)*mul for p in parts[1:]],rem,len(entries)


def walk(d,site,m):
    # In the site basis take the dense exponential, then project its first column.
    t=120*R(site)/m
    a=acb_mat([[C(0,-t*(2*int(i==j)-int((i-j)%d in (1,d-1)))) for j in range(d)]
               for i in range(d)])
    f=a.exp()
    return [sum(f[i,0]*(2*P*i*j/d).cos() for i in range(d)) for j in range(1,(d+1)//2)]


def check_all():
    base=read("bank16")
    oracle=catos(256)
    result={}
    for tag,ds in panels():
        p=base[tag]
        data=p["rows"]
        cat=0
        if tag!="walk":
            for d in ds:
                z=invert(derivative(oracle,d),range(1,257))
                a=box(grid(d)[0],64)
                check(all(z[4*n-1]==a.get(n,0) for n in range(1,65)),"CatOS principal")
                cat+=64
        calls=total=0
        for j,row in enumerate(data,1):
            buf=[]
            for d in ds:
                if tag=="walk":
                    vals=walk(d,j,len(data))
                    rem=R(0)
                else:
                    vals,rem,n=theta(d,j,len(data))
                    calls+=n
                for z in vals:
                    x,y=row[len(buf)]
                    check(max(abs(z.real*S-x),abs(z.imag*S-y))+rem*S<1,"raw bank mismatch")
                    buf.append(z)
            check(len(buf)==len(row),"columns")
            total+=len(buf)
            if j%4==0:
                print(tag,j,calls,"incomplete-gamma pairs",flush=True)
        result[tag]=dict(raw=total,gamma_pairs=calls,catos_principal=cat)
    return dict(panels=result,bank=pin("bank16"))


if __name__=="__main__":
    a=check_all()
    save("independent",a)
    print(a)
