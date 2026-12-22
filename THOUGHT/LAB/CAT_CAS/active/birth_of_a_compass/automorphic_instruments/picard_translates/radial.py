"""Spatial radial kernels, parameter motion, shell charges and quadrature.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search
"""
from base_t import *
from flint import arb_poly
from collections import Counter
rates=[(arb(j)/100,(arb(j)/100).sin()) for j in (2,8,25,48,70,82,90,110,135)]
def kernel(r):
    need(64<r<65,"r range")
    scale=(pi*r/2).exp()
    @lru_cache(None)
    def at(j):
        z=acb(j)
        c=[z.bessel_k(acb(0,r)).real*scale,-z.bessel_k(acb(1,r)).real*scale]
        for k in range(159):
            t=(j*j-r*r-k*k)*c[k]-j*(k+1)*(2*k+1)*c[k+1]
            if k:
                t+=2*j*c[k-1]
            if k>=2:
                t+=c[k-2]
            c.append(t/(j*j*(k+1)*(k+2)))
        P=arb_poly(c)
        def rate(a,s,order):
            v=(j-arb(".51"))*s
            d=min(arb(1),v/2) if order else arb(0)
            u=v-d
            return ((66*a-u).exp()*(a*(pi/(2*u)).sqrt()+1/u)/(d if order else 1)).upper()
        t=[ball(min(rate(a,s,h) for a,s in rates)/10**10+arb("1e-44")) for h in range(2)]
        return P,P.derivative(),*t
    def K(x,order):
        need(x>4,"argument")
        if x>155:
            a=b=ball(10**46*(-x).exp())
        else:
            j=round(float(x))
            need(abs(x-j)<arb(".51"),"Taylor")
            p,d,e,h=at(j)
            a=p(x-j)+e
            if order:
                b=d(x-j)+h
        if not order:
            return a
        r2=(r+ball("1e-10"))**2
        x2=x*x
        t=[a,-x*b]
        for j in range(3):
            v=(x2-r2-j*j)*t[j]+(j+1)*(2*j+1)*t[j+1]
            if j:
                v-=2*x2*t[j-1]
            if j==2:
                v+=x2*t[0]
            t.append(v/((j+1)*(j+2)))
        return t
    for m in (5,42,66,101,148):
        x=m+arb(".49")
        t=K(x,True)
        need(t[0].overlaps(acb(x).bessel_k(acb(0,r)).real*scale) and
             t[1].overlaps(x*acb(x).bessel_k(acb(1,r)).real*scale),"radial")
    return K
extra=Counter(x*x+y*y for x in range(1,26) for y in range(26) if 484<x*x+y*y<625)
a,s=rates[5]
def tail(y):
    need(y>arb(".70"),"fold")
    u=2*pi*y*s
    def bound(m):
        v=u*arb(m).sqrt()
        need(v>70,"shell")
        return 64*y**5*m**3*(65*a-v).exp()*(pi/(2*(v-4))).sqrt()
    ratio=(arb(27)/26)**8*(-u).exp()
    need(ratio<1,"convergence")
    return noise(sum(k*bound(m) for m,k in extra.items())+
                 26**2*bound(625)*(arb(26)/25)**6/(1-ratio))
def certify():
    # Strip integral over all heights. Low input reduces to two vertical
    # returns and one high mask, with total coefficient mass at most three.
    need(2*pi*arb(".6").cos()>arb("4.8"),"strip")
    bound=6*10**46*24*2**8/arb("4.8")**5
    length=arb(17).log()/2
    # Sum above y=1/sqrt(17) uses a geometric tail after shell 16.
    need((arb(18)/17)**8*(-arb("4.8")/arb(17).sqrt()).exp()<arb(".6"),"shell ratio")
    edge=6*bound*(sum(j**3 for j in range(1,16))+3*16**3)
    alias=2*edge*arb("14.4").exp()/((2*pi*64*arb(".6")).exp()-1)
    need(arb(4).exp()>54,"end")
    end=100*10**46*2**8*54**5*arb(-324).exp()
    need(alias+end<arb("1e-20"),"budget")
    return [ceil(alias*10**55),ceil(end*10**100)]
if __name__=="__main__":
    print(certify())
