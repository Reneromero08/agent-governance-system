"""Inspect the actual action on two spatial waves with no mixing weight.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search
"""
from spatial import *
def columns(i):
    C,W=charts(i)
    T={}
    for x in range(1,23):
        for y in range(23):
            n=x*x+y*y
            if n<=484:
                h=max(x,y),min(x,y)
                odd=(W[h]*(1 if x>y else -1) if 0<y!=x else arb(0))
                T.setdefault(n,[]).append((x,y,C[h],odd/4))
    return [(2*pi*arb(n).sqrt(),row) for n,row in sorted(T.items())]
def observe(a,K,T):
    def sample(z,Y):
        g,h=jet(z,Y,K,T)
        return [g,4*h]
    q=norm(a)
    root=arb(q).sqrt()
    w=phase(a)
    def matrix(p):
        return arb_mat([[z.real for z in p],[z.imag for z in p]])
    def pair(j):
        Y=(root.log()*j/2).exp()
        bare=sample(acb(0),Y)
        high=sample(acb(0),Y*root)
        low=sample(acb(0),Y/root)
        for z in reps(a):
            h=sample(z,Y/root)
            low=[u+4*v for u,v in zip(low,h)]
        out=[(w*u+w.conjugate()*v)/root for u,v in zip(high,low)]
        need(bare[0].imag.contains(0) and bare[1].real.contains(0),"parity")
        return matrix(bare),matrix(out)
    return [[[[box(z) for z in row] for row in m.tolist()] for m in pair(j)] for j in range(3)]
if __name__=="__main__":
    out=[]
    for i in range(7):
        T=columns(i)
        K=kernel(arb(get(source.files[i][0])["center"]))
        out.append([observe(a,K,T) for a in split[::2]])
    record("observed",out)
