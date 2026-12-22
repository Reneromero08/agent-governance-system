"""Isolated gas decoder. No spatial functions, coefficient tables or eigenbasis.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: observe dual coefficients from a finite complex gas panel
OFF-FRAME: theory with supplied weight, single prime mask and two local types
"""
import json
import sys
from functools import lru_cache
from hashlib import sha256
from flint import ctx,arb,acb,arb_mat,acb_mat

M,J,BITS = 448,3584,212


def need(t,why):
    if not t:
        raise ValueError(why)


def demodulate(records):
    count = len(records)
    angles = [2*arb(i).log()/arb(2*M).log() for i in range(1,M+1)]
    roots = [acb(x).exp_pi_i() for x in angles]
    total = acb_mat(M,count)
    # Accumulate V* diag(Fejer) y in blocks. Restart phases to bound
    # interval wrapping. Rows are independent right hand sides.
    for start in range(1-J,J,64):
        phases = []
        for x,r in zip(angles,roots,strict=True):
            v = acb(x*start).exp_pi_i()
            row = []
            for j in range(start,min(start+64,J)):
                row.append(v*(J-abs(j)))
                v *= r
            phases.append(row)
        samples = acb_mat([[acb(*a[j+J-1]) for k,a in records]
                           for j in range(start,min(start+64,J))])
        total += acb_mat(phases)*samples
    rows = total.tolist()
    rhs = arb_mat([[z.real for z in row]+[z.imag for z in row] for row in rows])
    rhs = rhs/(J**2*2**BITS)
    G = arb_mat(M,M)
    for i,t in enumerate(angles):
        G[i,i] = 1
        for j in range(i):
            a = (t-angles[j])/2
            G[i,j] = G[j,i] = ((J*a).sin_pi()/(J*a.sin_pi()))**2
    # Off-diagonal row sum < (log(2M) M/J)^2 < 3/4 by separation.
    need((arb(2*M).log()*M/J)**2<arb(3)/4,"conditioning")
    need(all(sum(r)-1<arb(3)/4 for r in G.tolist()),"row bound")
    X = G.solve(rhs)
    err = 4*(arb(2)**(1-BITS)+2*arb(M)**(-arb(45)/2)/45)
    return [[acb(0)]+[acb(X[i,c],X[i,c+count]) for i in range(M)]
            for c in range(count)],err


def local(x,err):
    def coeff(n):
        return x[n]*n**24
    def det(p):
        v = coeff(p)
        a = p*(v*v-coeff(p*p))
        e = p*err*p**24*(2*abs(v)+err*p**24+p**24)
        return a,e
    lost,wide = [],[]
    for p in range(2,22):
        if any(p%j==0 for j in range(2,p)):
            continue
        v,e = det(p)
        # A single forced zero suffices under the one-prime promise.
        # Leave every unresolved high determinant unclassified.
        if not e<arb(1)/10:
            wide.append(p)
            continue
        if abs(v)<=e:
            lost.append(p)
        else:
            need(abs(abs(v)-1)<=e,"determinant")
    need(len(lost)==1 and lost[0]%2,"single odd prime")
    p = lost[0]
    # Seek a generator that is also a prime with a measured square.
    g = next(l for l in range(2,22) if all(l%j for j in range(2,l))
             and l!=p and len({pow(l,u,p) for u in range(p-1)})==p-1)
    v,e = det(g)
    out = []
    for b in range(p-1):
        a = acb(2*arb(b)/(p-1)).exp_pi_i()
        if abs(a*a-v)<=e:
            row = [acb(0)]*p
            for i in range(p-1):
                row[pow(g,i,p)] = a**i
            out.append((b,row))
    need(len(out)==2,"two roots")
    return p,g,out,wide


@lru_cache(None)
def kernel(k,p,h):
    # Direct weights applied to Dirichlet coefficients. No point oracle.
    m,N = k//2,8*p
    vec = [acb(0)]*(M+1)
    fee = arb(0)
    pi = arb.pi()
    scale = (pi*h).exp()/(N*(p**m if h==p else 1))
    for j in range(-N//2,N//2):
        x = arb(2*j+1)/(2*N)
        z = acb(x,arb(1)/2)
        t = -1/(p*p*z)
        w = scale*acb(-2*h*x).exp_pi_i()/(p*z)**k
        # Absolute geometric majorant beyond the measured prefix.
        r = (-2*pi*t.imag).exp()
        d = arb(2*m+1)/2
        rho = r*(arb(M+2)/(M+1))**d
        need(rho<1,"tail")
        fee += abs(w)*arb(M+1)**d*r**(M+1)/(1-rho)
        q = (t*2).exp_pi_i()
        for start in range(1,M+1,32):
            b = w*(t*(2*start)).exp_pi_i()
            for n in range(start,min(M+1,start+32)):
                vec[n] += b
                b *= q
    tail = (-N*pi).exp()
    need(2**d*tail<1,"aliases")
    fee += 4*(1+arb(N)/h)**d*tail/(1-2**d*tail)
    return [w*n**(m+24) for n,w in enumerate(vec)],fee


def tick(x):
    # Center on a reproducible coarse lattice. Charge the exact offset.
    return int((x.mid()*10**10+arb(1)/2).floor().unique_fmpz())


def dual(k,p,h,x,err,row):
    a,tail = kernel(k,p,h)
    v = sum(a[n]*x[n]*row[n%p].conjugate() for n in range(1,M+1))
    noise = err*sum(abs(a[n]) for n in range(1,M+1) if n%p)
    i,j = tick(v.real),tick(v.imag)
    center = acb(i,j)/10**10
    radius = abs(v-center)+tail+noise
    units = int((radius.upper()*10**10).ceil().unique_fmpz())
    rad = arb(units)/10**10
    need(radius<=rad,"disk")
    return center,rad,[i,j,units]


def decode(k,x,err):
    p,g,choices,wide = local(x,err)
    readings = []
    viable = []
    for b,row in choices:
        a,e,d1 = dual(k,p,1,x,err,row)
        # Selection is made on the unit coefficient alone.
        ok = abs(a-arb(1)/p)<=e
        v,r,dp = dual(k,p,p,x,err,row)
        readings.append(dict(exponent=b,unit=d1,returned=dp,viable=ok))
        if ok:
            viable.append((v,r,b))
    verdict = "unresolved"
    if len(viable)==1:
        v,r,b = viable[0]
        c = arb(p*p-1)/(p*p)
        data = [w for w in (-1,1) if abs(v-w*c)<=r]
        if abs(v)<=2*(p-1)/(p*arb(p).sqrt())+r:
            data.append(0)
        if len(data)==1 and r<arb(1)/512:
            verdict = data[0]
    return dict(weight=k,p=p,generator=g,wide=wide,candidates=readings,verdict=verdict)


if __name__=="__main__":
    ctx.prec,ctx.threads = 352,1
    def guard(event,args):
        if event in ("open","subprocess.Popen","socket.connect"):
            raise PermissionError(event)
    sys.addaudithook(guard)
    digest = sha256()
    inputs = []
    for line in sys.stdin.buffer:
        digest.update(line)
        k,vs = json.loads(line)
        need(len(vs)==2*J-1,"record")
        inputs.append((k,vs))
    coeffs,error = demodulate(inputs)
    report = [decode(k,c,error) for (k,_),c in zip(inputs,coeffs,strict=True)]
    print(json.dumps(dict(digest=digest.hexdigest(),answers=report)))
