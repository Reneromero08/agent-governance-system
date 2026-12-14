"""Enclose a common log-magnitude grid from reflected waves without archived coefficients.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh wave227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import argparse
from hashlib import sha256
import time

from flint import acb, acb_poly, arb, ctx
import flint
from reflect227 import HERE, LIMIT, need, parameter, recover, spectra

COUNT, PERIOD, STRIDE, K, D, B = 31678,132,4,12000,1024,10
MAX = (COUNT-1+K)//STRIDE
SCALE = 10**14


def gap():
    return 2*arb.pi()/PERIOD


def bounded(sigma,T):
    # Upper bound for the missing part of the completed function.
    pi = arb.pi()
    def majorant(x):
        X = T+20+x
        a,b = x-sigma,x+sigma-1
        return ((X/(2*pi))**x*((a*a/D).exp()/a+(b*b/D).exp()/b)
                *(arb(D)*x*x/(2*X*X)).exp())
    mass = (2*pi*D).sqrt()
    u = gap()*(K-STRIDE)
    return (majorant(96)*mass*2/(94*LIMIT**94),
            3*(majorant(B-6)+majorant(B+6))*mass/arb(PERIOD*6//STRIDE).expm1(),
            3*majorant(B)*(2*D/u)*(-u*u/(2*D)).exp())


def completed(r, x, t):
    pi = arb.pi()
    s = acb(x,t)
    return (((s+1+acb(0,r))/2).gamma()*((s+1-acb(0,r))/2).gamma()
            *(-s*pi.log()-acb(0,pi/2)*(s-arb(1)/2)).exp())


def right_samples(coeff, r):
    # Recurrence in short blocks prevents wrapping error in the phases.
    step = gap()*STRIDE
    out = [acb(1) for _ in range(MAX+1)]
    error = arb(0)
    for n,c in enumerate(coeff[2:],2):
        a = c/(n**B)
        error += a.rad()
        theta = acb(0,-step*arb(n).log())
        w = theta.exp()
        for j in range(0,MAX+1,48):
            val = a.mid()*(theta*j).exp()
            for i in range(j,min(MAX+1,j+48)):
                out[i] += val
                val *= w
    e = arb(0,error)
    for j in range(MAX+1):
        out[j] = (out[j]+acb(e,e))*completed(r,B,j*step)
    # For even B, F(B-iu) = i exp(-pi u) conjugate(F(B+iu)).
    neg = [acb(0,1)*(-arb.pi()*j*step).exp()*out[j].conjugate()
           for j in range(K//STRIDE,0,-1)]
    return neg+out


def kernel(d):
    delta = gap()
    def elem(k):
        w = acb(d,-delta*k)
        return (w*w/D).exp()/w
    v = [elem(k) for k in range(K+1)]
    return [x.conjugate() for x in v[:0:-1]]+v


def convolve(f, g):
    # g[k+K] is a kernel at difference k=j-STRIDE*l.
    a = acb_poly(f)
    for offset in range(STRIDE):
        h = a*acb_poly(g[offset::STRIDE])
        for j in range(offset,COUNT,STRIDE):
            yield j,h[(2*K+j)//STRIDE]


def fold(f,sigma,one=False):
    plus = kernel(B-sigma)
    minus = kernel(1-B-sigma)
    h = arb(STRIDE)/PERIOD
    if one:
        return [h*sum(f[i]*plus[2*K-i*STRIDE]+f[i].conjugate()*minus[2*K-i*STRIDE]
                      for i in range(2*K//STRIDE+1))]
    out = [None]*COUNT
    for j,x in convolve(f,plus):
        out[j] = x
    for j,x in convolve([v.conjugate() for v in f],minus):
        out[j] = h*(out[j]+x)
    return out


def logs(f,r,sigma,one=False):
    bounds = [sum(bounded(sigma,T)) for T in (300,1510)]
    need(bounds[0]<arb("1e-50") and bounds[1]<arb("2e-15"),"Analytic budget")
    vals = fold(f,sigma,one)
    delta = gap()
    for j,v in enumerate(vals):
        t = j*delta
        need(t<1510,"Height")
        e = arb(0,bounds[0 if t<300 else 1])
        mag = abs(v+acb(e,e))/abs(completed(r,sigma,t))
        need(mag>0, "Nonpositive magnitude")
        yield mag.log()


def measure(s):
    coeff = recover(s)
    ctx.prec = 288
    r = parameter(s)
    f = right_samples(coeff,r)
    base, = logs(f,r,arb(5)/2,True)
    values = []
    peak = arb(0)
    for a in logs(f,r,arb(7)/5):
        y = a-base
        k = int((y.mid()*SCALE+arb(1)/2).floor().unique_fmpz())
        err = abs(y-arb(k)/SCALE).upper()
        need(err<arb("1e-12"),"Unresolved reading at "+str(len(values)))
        peak = max(peak,err)
        values.append(k)
    need(len(values)==COUNT,"Missing sites")
    return ("".join(str(k)+"\n" for k in values)).encode("ascii"),peak


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    parser.add_argument("--packet",type=int,choices=range(7))
    args = parser.parse_args()
    need(flint.__version__=="0.9.0","Use python-flint 0.9.0")
    for i,s in enumerate(spectra()):
        if args.packet is not None and args.packet!=i:
            continue
        name = HERE/("wave227_"+str(i)+".txt")
        start = time.monotonic()
        raw,error = measure(s)
        if args.write:
            with name.open("xb") as f:
                f.write(raw)
        need(name.read_bytes()==raw,"Transcript drift")
        print(i,sha256(raw).hexdigest(),error.str(6),round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    run()
