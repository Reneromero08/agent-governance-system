"""Price numerical fit errors using integer matrices and ball logarithms.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh posterior260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

from fractions import Fraction as F
from functools import lru_cache
from math import ceil,floor
from pathlib import Path
import os
import numpy as np
from flint import arb,ctx,fmpz_mat

from grade254 import load
from frame257 import ball
from observer258 import AT,NS,IDS,SCALE,plan
from observer259 import base
from thin258 import COORD,BASE,H,ODD,MAX,caps
from peel227 import need,digest,encoded,lock,save,mode

# Ratios are m/5. X is the exact grid of the 620 fitted coordinates.
# Z carries every mixed product, including the special term at norm 2560.
X = 1<<80
Z = 128*X*X
U = 1<<60
N = 10240
S = 128
E = BASE/2**27
PRICE = 10**12
SOURCE = ("PLAN260.md","posterior260.py","stimulus260.json","observer259.py",
          "observer258.py","thin258.py","thin258.json","audit258.json",
          "joint259.json","joint259.py","frame257.py","residual257.py")


def tapes():
    # Only the paid logs are in this file, one anonymous level per column.
    path = Path(os.environ["TMPDIR"])/"stimulus260.i8"
    raw = path.read_bytes()
    need(digest(raw)==load("stimulus260.json")["public"],"Changed stimulus")
    return np.frombuffer(raw,dtype="<i8").reshape(N,76).copy()


@lru_cache(maxsize=1)
def bounds():
    a,b = caps()
    return [floor((a|b)[F(m,5)]*X) for m in COORD]


def proposal(grid,packet):
    # The full borrowed tape is restored inside base().
    y = base(plan(grid),packet)[0][IDS]
    return [[max(-h,min(h,round(F(float(z))*X))) for z,h in zip(row,bounds(),strict=True)]
            for row in y.T]


def lift(free):
    need(all(abs(x)<=h for x,h in zip(free,bounds(),strict=True)),"Box")
    d = dict(zip(COORD,free,strict=True))
    z = {m:q*(Z//X) for m,q in d.items()}
    z[2560] = d[80]*(128*d[160]-d[40])
    for m in ODD:
        for k in range(1,9):
            if (m<<k)<=MAX:
                z[m<<k] = 128*d[m]*d[5<<k]
    need(len(z)==len(NS) and sum(map(abs,z.values()))*100<38*Z,"Mass")
    return [z[m] for m in NS]


def nearest(x):
    return int((x+arb(1)/2).floor().unique_fmpz())


def phases():
    # Frequency sign is immaterial here, because the log takes the modulus.
    # Each block phase is enclosed to 1/(2U) per component.
    freq = [(arb(m)/5).log()*ball(H)/2 for m in NS]
    def table(k):
        def pair(w):
            si,co = (w*k).sin_cos()
            return nearest(co*U),nearest(si*U)
        return [pair(w) for w in freq]
    a = [table(i) for i in range(S)]
    for j in range(0,N,S):
        b = table(j)
        u,v = [],[]
        for row in a:
            u.append([(c*x-s*y)//U for (c,s),(x,y) in zip(b,row,strict=True)])
            v.append([(c*y+s*x)//U for (c,s),(x,y) in zip(b,row,strict=True)])
        yield j,u,v


def residuals(packet,coefficients,unit):
    # Integers in units of 1/U. The final radius of 6/U includes
    # phase reconstruction, the logarithm and exporting the midpoint.
    # Require the same mass limit for all callers.
    need(all(100*sum(map(abs,z))<38*unit for z in coefficients),"Normalization")
    z = fmpz_mat(coefficients).transpose()
    K = unit*U
    for j,a,b in phases():
        x = (fmpz_mat(a)*z).tolist()
        y = (fmpz_mat(b)*z).tolist()
        out = []
        for i,(u,v) in enumerate(zip(x,y,strict=True)):
            row = []
            for o,t,r in zip(packet[j+i],u,v,strict=True):
                mag = (t+K)**2+r**2
                log = (arb(mag)/(K*K)).log()/2
                row.append(nearest(U*(arb(int(o))/SCALE-log)))
            out.append(row)
        yield j,a,out


def charges(packet,coefficients,unit,d):
    # Exact covariance with the approximate phases. Restore the true
    # phase/log uncertainties analytically after accumulating all blocks.
    c = len(coefficients)
    m = len(COORD)
    lo,hi = [5*U]*c,[-5*U]*c
    wsum = [0]*m
    cm = [0]*m
    y = fmpz_mat(m,c)
    cy = fmpz_mat(m,c)
    for j,a,r in residuals(packet,coefficients,unit):
        for i,t in enumerate(zip(*r,strict=True)):
            lo[i],hi[i] = min(lo[i],min(t)),max(hi[i],max(t))
        t = fmpz_mat(r)
        weights = []
        product = []
        for q,(index,ell) in enumerate(zip(IDS,d["L"],strict=True)):
            h = min(ell,2*N-ell)
            w = [min(h,N-i)*(2 if i else 1) for i in range(j,j+S)]
            u = [f*row[index] for f,row in zip(w,a,strict=True)]
            weights.append(w)
            product.append(u)
            wsum[q] += sum(w)
            cm[q] += sum(u)
        y += fmpz_mat(weights)*t
        cy += fmpz_mat(product)*t
        if j%2048==0:
            print("certified sites",j+S,flush=True)
    need(wsum==[a*(2*N-a) for a in d["L"]],"Row masses")
    costs = []
    for col in range(c):
        span = F(hi[col]-lo[col],2*U)
        # Center the approximate log residual at the middle of its range.
        # 4*6/U covers logs. 4*4*span/U covers the cosine, including DC.
        extra = (24+16*span)/U
        def price(q):
            total = wsum[q]
            num = int(cy[q,col])*total-cm[q]*int(y[q,col])
            direct = F(2*abs(num),(U*total)**2)
            return (direct+extra)/F(d["certificate"][q],10**6)
        costs.append((span+F(6,U),max(map(price,range(m)))))
    return costs


def envelope(t,r,d):
    # See CONTOUR260.md. These constants round the two Study 259
    # certificates upward. The extra charge buys the numerical residual.
    gain = F(19490,10**6)
    full = F(72046,10**6)
    rho = F(d["rate"])
    need(0<rho<1,"Contractive frame")
    simple = gain*(1+t/E)
    projected = gain+full*r/(E*(1-rho))
    return dict(raw=ceil(t*U),projected=ceil(r*U),direct_cap=ceil(PRICE*simple),
                projected_cap=ceil(PRICE*projected),radius=ceil(PRICE*min(simple,projected)))


def run():
    d = load("thin258.json")["design"]
    need(len(load("audit258.json")["rows"])==620,"Previous base audit")
    g = load("joint259.json")
    row = g["rows"]["1/2"]
    need(g["depth"]==27 and 10**6*row["joint"]<=19490*g["unit"]
         and 10**6*row["marginal"]<=72046*g["unit"],"Prior bound")
    packet = tapes()
    before = digest(packet.tobytes())
    x = proposal(d,packet)
    ctx.threads,ctx.prec = 1,192
    beta = [lift(row) for row in x]
    costs = charges(packet,beta,Z,d)
    need(before==digest(packet.tobytes()),"Raw tape restoration")
    data = [dict(input=digest(col.tobytes()),x=w,**envelope(t,r,d))
            for col,w,(t,r) in zip(packet.T,x,costs,strict=True)]
    print("posterior",len(data),min(v["radius"] for v in data)/PRICE,
          max(v["radius"] for v in data)/PRICE,flush=True)
    return dict(before=before,restored=True,unit=U,grid=X,price=PRICE,rows=data)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    save("posterior260.json",encoded(dict(inputs=src,**run())),write)
