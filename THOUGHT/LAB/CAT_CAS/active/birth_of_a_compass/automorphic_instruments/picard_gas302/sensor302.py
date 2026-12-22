"""Shell acquisition. Reuse Study 295 folded projection beyond the cutoff.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify302.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover cross-prime constraints from angular channels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 65.85 <= r < 67.35
OFF-FRAME: numerical transfer from filtered gas measurements
"""
from math import pi,ceil,isqrt
from scan302 import np,kernel,check
from measure290 import Grid,fold

def address(z):
    return tuple(sorted((abs(int(z.real)),abs(int(z.imag))),reverse=True))


def project(grid,k,c,z,density):
    # A generic eight-element orbit has cosine basis 4*(cos cos + cos cos).
    # Its coefficient is the quadrant mean after multiplication by cos cos.
    a,b = address(z)
    check(a>b>0,"orbit")
    q = ceil(density*abs(z))+3
    h = k.r/(2*pi*abs(z))
    i,j = np.tril_indices(q)
    x,y = (i+.5)/(2*q),(j+.5)/(2*q)
    f = lambda t,u:np.cos(2*pi*t*a)*np.cos(2*pi*u*b)
    weights = f(x,y)+np.where(i!=j,f(y,x),0.)
    check(abs(4*weights@(f(x,y)+f(y,x))/q**2-1)<1e-11,"projection normalization")
    total = 0.
    for start in range(0,len(i),512):
        sl = slice(start,start+512)
        u,v,t = fold(x[sl],y[sl],h)
        field = (grid.cosines(u,v)*k(np.outer(t,grid.freq)))@c*t
        total += float(weights[sl]@field)
    return float(total/(q**2*h*k.turn))


def support():
    return [n for n in range(1,401)
        if any(a*a+b*b==n for a in range(21) for b in range(a+1))
        and all(n%(d*d) for d in range(2,isqrt(n)+1))
        and sum(n%d==0 for d in range(1,n+1))<=4]


def shells(k,g,norms,second):
    h=k.r/(36*pi)
    c,res=g.solve(k,(.97*h,1.07*h,.66) if second else (h,1.11*h,.63))
    table=dict(zip(g.modes,c.tolist(),strict=True))
    rows={}
    for n in norms:
        terms=[]
        for a in range(1,isqrt(n)+1):
            b=isqrt(n-a*a)
            if a*a+b*b!=n or b>a:
                continue
            v=table.get((a,b))
            if v is None:
                v=project(g,k,c,complex(a,b),2. if second else 1.75)
            terms.append((a,b,v))
        check(terms,"empty orbit")
        rows[n]=terms
    return float(res),rows


def series(rows,m):
    # Pair the two conjugate unit classes. Axis or diagonal has one.
    return [float(sum(v*(1 if b==0 or a==b else 2)*np.cos(m*np.arctan2(b,a))
                      for a,b,v in orbit)) for orbit in rows.values()]
