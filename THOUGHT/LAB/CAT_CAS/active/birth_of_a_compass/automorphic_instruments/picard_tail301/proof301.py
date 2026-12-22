"""Integer verification of spatial inversion inequalities over spectral intervals.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify301.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 can any admissible infinite odd expansion reverse the retained arithmetic pairing?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: frozen Study 300 locations and all 48 relative reversals
OFF-FRAME: conditional analytic exclusion for bounded automorphic waves
"""
from pathlib import Path
import json,sys,hashlib
from math import isqrt
from flint import arb,acb,ctx,fmpz_mat
import numpy as np
from scipy.linalg import svd

Q,W,V=10**15,10**14,10**9
MODES=sorted((i*i+j*j,i,j) for i in range(2,43) for j in range(1,i) if i*i+j*j<=42**2)
L=sum(m<=22**2 for m,i,j in MODES)
IDS=[MODES.index((i*i+j*j,i,j)) for i,j in [(2,1),(3,2),(4,1)]]
MS=[m for m,i,j in MODES]
CAP=[isqrt(m)//2+1 for m in MS]
LEFT=range(50,72,3)
RIGHT=(51,57,63,69,*range(74,130,5))
SHIFTS=(1,2,3,5,8,12,18,28,40,60,75,90,100,120,140)
KLIST=(10,9,8,7)


def check(c,msg):
    if not c:
        raise ValueError(msg)


def up(v):
    return int(v.upper().ceil().unique_fmpz())


def fixed(x):
    t=x*Q
    n=int((t.mid()+arb(1)/2).floor().unique_fmpz())
    check(abs(t-n)<1,"unresolved Arb ball")
    return n


def ceiling(n,d):
    return -(-n//d)


def tail(j,h):
    # Bound |A|<=rho S/2, |f|<=2. At most (k+1)^2 modes in shell k.
    t=2*arb.pi()*h*arb(1).sin()
    check(j*t>2,"monotone shell")
    first=(j+1)**3*h*(66-j*t).exp()*(arb.pi()/(2*j*t)).sqrt()
    ratio=(arb(j+2)/(j+1))**3*(-t).exp()
    check(ratio<1,"series")
    return first/(1-ratio)


def envelope(x,height=False):
    prices=[]
    for j in SHIFTS:
        a=arb(j)/100
        v=x*a.sin()
        if height and not v>arb(1)/2:
            continue
        g=(arb.pi()/(2*v)).sqrt()
        prices.append(up(Q*(66*a-v).exp()*(g if height else a*g+1/v)))
    return min(prices)


def spatial(t,h):
    # Return h*f on 20 angular coordinates at horizontal radius t.
    out=[]
    for j in range(20):
        theta=arb.pi()*(2*j+1)/160
        x,y=2*arb.pi()*t*theta.cos(),2*arb.pi()*t*theta.sin()
        X=[(x*i).sin() for i in range(43)]
        Y=[(y*i).sin() for i in range(43)]
        out.append([fixed(h*(X[i]*Y[k]-X[k]*Y[i])) for m,i,k in MODES])
    return out


def geometry():
    h=1/arb(2).sqrt()
    fees=[up(2*h*envelope(2*arb.pi()*h*arb(m).sqrt(),True)) for m in MS[:L]]
    shell=up(Q*tail(22,h))
    pair=up(2*Q*tail(42,arb(1)/2))
    inputs={}
    for i in [*LEFT,*RIGHT]:
        x={m:2*arb.pi()*arb(m).sqrt()*i/100 for m in sorted(set(MS))}
        inputs[i]=(x,{m:envelope(v) for m,v in x.items()})
    panels=[]
    der=[]
    for i in LEFT:
        for j in RIGHT:
            y,z=arb(i)/100,arb(j)/100
            t=(y/z-y*y).sqrt()
            check(t>0 and (t*t+y*y-y/z).contains(0),"pair")
            R,S=spatial(t,y),spatial(t*z/y,z)
            a=[inputs[i][1][m] for m in MS]
            b=[inputs[j][1][m] for m in MS]
            for l,r in zip(R,S,strict=True):
                der.append([ceiling(V*((abs(u)+1)*c+(abs(v)+1)*d),Q**2)
                    for u,v,c,d in zip(l,r,a,b,strict=True)])
            panels.append((i,j,R,S))
    return inputs,panels,fmpz_mat(der),fees,shell,pair


def equations(center,inputs,panels):
    r=arb(center)
    check(r-16*arb("1e-7")>64 and r+16*arb("1e-7")<66,"spectral range")
    scale=(arb.pi()*r/2).exp()
    nu=acb(0,r)
    def radial(x):
        if x>130:
            v=130*arb(1).sin()
            check(Q*(66-v).exp()*(arb.pi()/(2*v)).sqrt()<1,"large kernel")
            return 0
        k=scale*acb(x).bessel_k(nu).real
        check(abs(k)<5,"kernel size")
        return fixed(k)
    x=r-2
    lower=scale*acb(x).bessel_k(nu).real-arb(envelope(x))/(Q*10**7)
    check(x*lower>4*arb(2).sqrt()*arb.pi(),"uniform projection")
    tab={}
    for i,(xs,_) in inputs.items():
        values={m:radial(v) for m,v in xs.items()}
        tab[i]=[values[m] for m in MS]
    matrix=[]
    for i,j,R,S in panels:
        for l,rhs in zip(R,S,strict=True):
            matrix.append([(a*b+c*d+Q//2)//Q for a,b,c,d in
                zip(l,tab[i],rhs,tab[j],strict=True)])
    return matrix,-up(-x*lower*10**8)


def proposal(A):
    # A suggestion only. Replace by any integers and the verification still applies.
    a=np.array(A,dtype=float)[:,1:]/Q
    u,s,v=svd(a,full_matrices=False,check_finite=True)
    k=int(np.sum(s>1e-11))
    dual=(v[:k,:L-1].T/s[:k])@u[:,:k].T
    return [[round(float(z)*W) for z in row] for row in dual]


def dual_fees(A,rows,der,pair):
    # Matrix entries in Q ticks. The first column fixes a sign convention.
    n=len(MS)
    exact=(fmpz_mat(rows)*fmpz_mat(A)).tolist()
    pos=[[abs(v) for v in row] for row in rows]
    slope=(fmpz_mat(pos)*der).tolist()
    norm=list(map(sum,pos))
    p=[Q*W]+[-int(row[0]) for row in exact]
    base=[]
    for i,row in enumerate(exact,1):
        check(len(row)==n,"width")
        base.append([(0 if j==0 else abs(int(v)-(W*Q if i==j else 0)))
                     +32*norm[i-1] for j,v in enumerate(row)])
    return p,base,slope,[int(s*pair) for s in norm]


def close(duals,fees,shell,k):
    # |A_j - p_j A_0| <= a_j |A_0| + b_j S, all feedback rounded up.
    p,base,slope,t=duals
    T=Q*W
    R=10**k
    E=[[int(b)+ceiling(int(d)*Q,R*V) for b,d in zip(u,v,strict=True)]
        for u,v in zip(base,slope,strict=True)]
    high=[z+sum(v*c for v,c in zip(row[L:],CAP[L:],strict=True)) for z,row in zip(t,E,strict=True)]
    low=fmpz_mat([row[:L] for row in E])
    a=[0]*L
    b=[0]+[T*x for x in CAP[1:L]]
    # First iterate starts from |A_j| <= CAP_j*S, not a centered error.
    center=[T]+[0]*(L-1)
    for _ in range(6):
        result=(low*fmpz_mat([[u,v] for u,v in zip(center,b,strict=True)])).tolist()
        a=[0]+[ceiling(int(row[0]),T) for row in result]
        b=[0]+[h+ceiling(int(row[1]),T) for h,row in zip(high,result,strict=True)]
        center=[abs(v)+y for v,y in zip(p,a,strict=True)]
    mass=sum(u*v for u,v in zip(fees,center,strict=True))
    leak=T*shell+sum(u*v for u,v in zip(fees,b,strict=True))
    den=Q*T-leak
    intervals=[]
    if den>0:
        for j in IDS:
            radius=a[j]*den+b[j]*mass
            intervals.append([((p[j]*den-radius)*Q)//(den*T),
                              ceiling((p[j]*den+radius)*Q,den*T)])
    return dict(power=k,feedback=ceiling(leak,T),mass=ceiling(mass,T),
        supBound=ceiling(mass,den) if den>0 else None,ratios=intervals,
        price=[[p[i],a[i],b[i]] for i in IDS],tailCharge=max(t))


def produce(centers):
    ctx.prec,ctx.threads=512,1
    inputs,panels,der,fees,shell,pair=geometry()
    print("geometry",len(MS),L,len(panels)*20,pair,shell,flush=True)
    out=[]
    for center in centers:
        A,anchor=equations(center,inputs,panels)
        weights=proposal(A)
        duals=dual_fees(A,weights,der,pair)
        bounds=[close(duals,fees,shell,k) for k in KLIST]
        fingerprint=hashlib.sha256(json.dumps(weights,separators=(",",":")).encode()).hexdigest()
        out.append(dict(center=center,projection=anchor,dual=fingerprint,bounds=bounds))
        print(center,[(k["power"],k["supBound"],k["ratios"][1:]) for k in bounds[:1]],flush=True)
    return dict(Q=Q,W=W,V=V,low=L,modes=len(MS),equations=len(panels)*20,
                globalTail=shell,pairTail=pair,rows=out)
