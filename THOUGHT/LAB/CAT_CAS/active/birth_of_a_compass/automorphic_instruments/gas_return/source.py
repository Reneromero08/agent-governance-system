"""Independent holomorphic sources. Only the scorer sees their labels.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: observe dual coefficients from a finite complex gas panel
OFF-FRAME: theory with supplied weight, single prime mask and two local types
"""
import hashlib
from pathlib import Path
import sys
from flint import ctx,arb,acb,acb_mat,fmpq,fmpq_mat,fmpz_mat,fmpz_poly

parent = Path(__file__).resolve().parents[1]
sys.path.extend(str(parent/d) for d in ("cusp_rejection","blind_projection"))
from spectrum import signed_space,modes
from waves import forms

END = 768
J = 3584
S = 2**212


def need(t,why):
    if not t:
        raise ValueError(why)


def new(p,k):
    # eta(z)^r eta(pz)^s has leading exponent j and weight k.
    n = k*(p+1)//12
    pent = [1]+[0]*END
    for h in range(-30,31):
        j = h*(3*h-1)//2
        if j<=END:
            pent[j] = (-1)**abs(h)
    e = fmpz_poly(pent)
    a = fmpz_poly([pent[i//p] if i%p==0 else 0 for i in range(END+1)])
    basis,fricke = [],[]
    ids = range(1,n)
    for j in ids:
        s = (24*j-2*k)//(p-1)
        r = 2*k-s
        need(r+p*s==24*j and p*r+s==24*(n-j) and s%2==0 and (r-s)%4==0,"eta")
        def power(f,t):
            if t>=0:
                return f.pow_trunc(t,END+1)
            g = f.pow_trunc(-t,END+1)
            z = fmpz_poly([1])
            h = 1
            while h<=END:
                h *= 2
                z = z.mul_low(2-z.mul_low(g,h),h)
            need(g.mul_low(z,END+1)==fmpz_poly([1]),"series inverse")
            return z
        v = power(e,r).mul_low(power(a,s),END+1-j)
        basis.append(fmpz_poly([0]*j+v.coeffs()))
        fricke.append(fmpq(p)**((r-s)//4))
    leading = fmpz_mat([[b[j] for b in basis] for j in ids])
    need(leading.det()==1,"basis")
    inv = leading.inv(integer=True)
    W = fmpq_mat([[fricke[j-1] if i+j==n else 0 for j in ids] for i in ids])
    U = inv*fmpz_mat([[b[p*i] for b in basis] for i in ids])

    def Hecke(q):
        return inv*fmpz_mat([[b[q*i]+(q**(k-1)*b[i//q] if i%q==0 else 0)
                             for b in basis] for i in ids])
    T = Hecke(2)
    need(W*W==fmpq_mat(T**0) and W*T==T*W and T*U==U*T,"operators")
    count = 0
    for w in (-1,1):
        u = -w*p**(k//2-1)
        sector = signed_space(U,T,W,u,w)
        if sector is None:
            continue
        poly = sector[1].charpoly()
        fallback = poly.gcd(poly.derivative()).degree()>0
        if fallback:
            sector = signed_space(U,T+Hecke(3),W,u,w)
        for lam,v in modes(*sector):
            c = [sum(b[i]*x for b,x in zip(basis,v,strict=True)) for i in range(END+1)]
            need(c[1].contains(1) and c[p].contains(u),"normalization")
            need(all(c[p*i].overlaps(u*c[i]) for i in range(1,END//p+1)),"U")
            for h in (2,3):
                need(all((c[h*i]+(h**(k-1)*c[i//h] if i%h==0 else 0)).overlaps(c[h]*c[i])
                         for i in range(1,END//h+1)),"extension")
            need((c[2]+(c[3] if fallback else 0)).overlaps(lam),"line")
            count += 1
            yield w,c,fallback
    need(count==n-1-2*(k//12),"incomplete newspace")


def population():
    ctx.prec,ctx.threads = 1536,1
    rows = []
    for p,k in ((7,12),(7,24),(5,24)):
        sources = [(0,c,False) for _,c in forms(k//12)]+list(new(p,k))
        for j,(w,c,fallback) in enumerate(sources):
            for tag in (("0++++++","0++-+--") if p==7 else ("0+iI-","0+Ii-")):
                expected = arb(w)*(p*p-1)/(p*p) if w else (1-p)*c[p]/p**(1+k//2)
                rows.append((k,p,j,w,tag,expected,c,fallback))
    need(len(rows)==56,"count")
    return sorted(rows,key=lambda r:hashlib.sha256(str(r[:5]).encode()).digest())


def ticks(x):
    z = x*S
    i = int((z.mid()+arb(1)/2).floor().unique_fmpz())
    need(abs(z-i)<1,"gas rounding")
    return i


def gas(rows):
    ctx.prec,ctx.threads = 352,1
    need(arb(END)**(-arb(45)/2)*2*S/45<arb(1)/100,"tail")
    phase = {"0":0,"+":1,"-":-1,"i":acb(0,1),"I":acb(0,-1)}
    ids = range(1,END+1)
    V = acb_mat([[phase[tag[n%p]]*c[n]/n**(k//2+24)
                  for k,p,j,w,tag,ans,c,fb in rows] for n in ids])
    angles = [-2*arb(n).log()/arb(896).log() for n in ids]
    roots = [acb(x).exp_pi_i() for x in angles]
    lookup = {row[:5]:i for i,row in enumerate(rows)}
    other = [lookup[k,p,j,w,tag.translate(str.maketrans("iI","Ii"))] for k,p,j,w,tag,*_ in rows]
    table = [[] for _ in rows]
    for start in range(0,J,64):
        powers = [acb(start*t).exp_pi_i() for t in angles]
        block = []
        for _ in range(64):
            block.append(powers)
            powers = [x*r for x,r in zip(powers,roots,strict=True)]
        values = acb_mat(block)*V
        for j in range(64):
            for i,t in enumerate(table):
                z = values[j,i]
                t.append((ticks(z.real),ticks(z.imag)))
    for i,(k,*_) in enumerate(rows):
        yield [k,[(a,-b) for a,b in table[other[i]][:0:-1]]+table[i]]
