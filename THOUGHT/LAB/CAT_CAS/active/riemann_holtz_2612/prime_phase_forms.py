"""Conductor, pole and mixed-mode controls in log coordinates.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B prime_phase_forms.py
"""
from math import exp, log, sqrt, pi, isqrt, fsum, expm1
from cmath import exp as wave
import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import toeplitz
from scipy.special import digamma


def coefficients(N):
    # Delta/q = (sum (-1)^r(2r+1) q^T_r)^8. Differentiate formally.
    sparse = [(r*(r+1)//2, (-1)**r*(2*r+1)) for r in range(1,isqrt(2*N)+1)]
    tau = [0,1]
    for n in range(1,N):
        v = 0
        for k,a in sparse:
            if k>n:
                break
            v += (9*k-n)*a*tau[n+1-k]
        b,rem = divmod(v,n)
        if rem:
            raise ArithmeticError(n)
        tau.append(b)
    if tau[1:6] != [1,-24,252,-1472,4830]:
        raise ValueError('Delta')
    pp, delta, rs, fourth = {}, {}, {}, {}
    for p in range(2,N+1):
        if any(p%q==0 for q in range(2,isqrt(p)+1)):
            continue
        n,prev,cur = p,2,tau[p]
        while n<=N:
            pp[n] = p
            square = cur**2 / n**11
            delta[n] = cur/n**5.5*log(p)
            rs[n] = square*log(p)
            fourth[n] = ((square-2)**2-2)**2*log(p)
            n *= p
            prev,cur = cur,tau[p]*cur-p**11*prev
    return pp,delta,rs,fourth


def log_derivative(a):
    # Triangular series division by scattering each divisor forward.
    out = np.zeros(len(a))
    for n in range(2,len(a)):
        out[n] += log(n)*a[n]
        out[2*n::n] -= out[n]*a[2:1+(len(a)-1)//n]
    return dict(enumerate(out[2:],2))


def form(N,step,w,lam,pole,constant,gammas,pp):
    # Inverse Fourier transform the digamma difference directly in log space.
    # gamma = exp(constant*s) product Gamma(a+b*(s-1/2)).
    rows = []
    for j in range(N):
        d = j*step
        def g(x):
            t = abs(2*(x-d))
            y = (2/3-t*t+t**3/2) if t<1 else max(0,2-t)**3/6
            return .5*y*wave(1j*w*x)
        arch = 2*constant*g(0)
        for a,b in gammas:
            def kernel(x):
                return (2*g(0)-g(b*x)-g(-b*x))*exp(-a*x)/(-expm1(-x))
            knots = [abs(d+h/2)/b for h in range(-2,3)]
            integ,err = quad_vec(kernel,0,180,points=knots,epsabs=1e-11,epsrel=1e-11)
            if err>1e-8:
                raise ArithmeticError(err)
            arch += b*(2*digamma(a)*g(0)+integ)
        poles = 0
        if pole:
            for t in (.5+1j*w,-.5+1j*w):
                poles += wave(t*d)*((wave(t/2)+wave(-t/2)-2)*2/t**2)**2
        row = np.full(2,arch+poles,complex)
        for n,c in lam.items():
            if log(n)>d+1:
                continue
            v = (c*g(log(n))+c.conjugate()*g(-log(n)))/sqrt(n)
            row[0] -= v
            if n in pp:
                row[1] -= v
        rows.append(row)
    return [float(np.linalg.eigvalsh(toeplitz(col))[0]) for col in np.array(rows).T]


def blind_pair():
    # F = 1+c*z+z^2 with z=q^(1/2-s), completed by dividing by z.
    # For c=2 count the coincident roots twice. Test independently from zeros.
    q = 2053
    if any(q%k==0 for k in range(2,isqrt(q)+1)):
        raise ArithmeticError('prime')
    L = log(q)
    for c in (1,2,3):
        roots = np.roots([1,c,1]) if c!=2 else [-1.,-1.]
        if c==3 and not all(abs(log(abs(r)))>0.9 for r in roots):
            raise ValueError('radial control')
        # Coefficients of -F'/F through q, sufficient since 2*L > L+1.
        for N,step,w in [(2,6.5,85.69934848537759),(9,.5,0),(2,L,0)]:
            v = form(N,step,w,{q:c*sqrt(q)*L},0,L,[],{q})
            expected = 2*L/3
            if step==L:
                expected -= c*L/3
            elif N==9:
                expected -= np.cos(pi/10)*L/3
            if max(abs(u-expected) for u in v)>1e-10:
                raise ValueError('log side')
            # The Fourier transforms multiply at gamma and conjugate(gamma).
            # Do not use a squared modulus for nonreal spectral parameters.
            gam = np.concatenate([(2*pi*np.arange(-4096,4097)+1j*np.log(complex(r)))/L
                                  for r in roots])
            t = gam+w
            weights = .25*np.sinc(t/(4*pi))**4
            col = [np.sum(weights*np.exp(1j*t*step*j)) for j in range(N)]
            minimum = np.linalg.eigvalsh(toeplitz(col))[0]
            if abs(minimum-expected)>1e-7:
                raise ValueError(('zero side',minimum,expected))
            print('polynomial',c,N,round(step,5),round(expected,8),round(minimum,8))


def main():
    blind_pair()
    pp,delta,rs,fourth = coefficients(12**4)
    sums = [fsum(v for n,v in arr.items() if n<=300)/600 for arr in (rs,fourth)]
    np.testing.assert_allclose(sums,[.47114747,.83048295],atol=1e-8)
    print('all / fourth',*sums)
    # Compare a known injected mode with the same mode in quadrature.
    js = range(5,13)
    raw = [fsum(v*(1/n-1/j**4) for n,v in rs.items() if n<=j**4)-4*log(j) for j in js]
    base = np.array(raw)-np.mean(raw)
    scale = np.array(list(js))**2
    rms = lambda r: float(np.mean((scale*r)**2)**.5)
    print('RMS',rms(base))
    np.testing.assert_allclose(rms(base),.0888326,atol=1e-7)
    for beta,ref in zip((.6,.7,.8,.9),(.097507,.141500,.288488,.683656)):
        z = beta+9.222379j
        wavelet = np.array([-2*j**(4*(z-1))/(z*(z-1)) for j in js])
        np.testing.assert_allclose(rms(base+wavelet.real),ref,atol=1e-6)
        print(beta,*[round(rms(base+x),7) for x in (wavelet.real,wavelet.imag,-wavelet.real)])
    size = int(exp(7.5))+1
    k = (sqrt(10-2*sqrt(5))-2)/(sqrt(5)-1)
    dh = log_derivative(np.resize([0.,1,k,-k,-1],size))
    a = np.zeros(size)
    for i in range(-isqrt(size),isqrt(size)+1):
        for j in range(-4,5):
            n = i*i+100*j*j
            if 0<n<size:
                a[n] += .5
    ep = log_derivative(a)
    zeta = {n:log(p) for n,p in pp.items()}
    chi = {n:[0,1,1j,-1j,-1][n%5]*v for n,v in zeta.items()}
    if abs(dh[6]-(1+k*k)*log(6))>1e-12 or abs(ep[100]-log(100))>1e-12:
        raise ValueError('mixed mode')
    rows = [
        ('zeta',zeta,1,-log(pi)/2,[(.25,.5)]),
        ('chi',chi,0,log(5/pi)/2,[(.75,.5)]),
        ('DH',dh,0,log(5/pi)/2,[(.75,.5)]),
        ('Z100',ep,1,log(10/pi),[(.5,1)]),
        ('Delta',delta,0,-log(2*pi),[(6,1)]),
        ('RS',rs,1,-2*log(2*pi),[(.5,1),(11.5,1)])]
    for name,*params in rows:
        vals = [v for args in [(2,6.5,85.69934848537759),(9,.5,0)]
                for v in form(*args,*params,pp)]
        if (vals[0]<0,vals[2]<0)!=(name=='DH',name=='Z100'):
            raise ValueError((name,vals))
        if (vals[1]<0,vals[3]<0)!=(False,name in ('DH','Z100')):
            raise ValueError(('filtered',name,vals))
        print(name,*[round(x,9) for x in vals])


if __name__=='__main__':
    main()
