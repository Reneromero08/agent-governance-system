"""Evaluate a unit circle series with one aggregate error charge.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search
"""
import spatial as S
from spatial import *
def integrate(row,start,dt):
    centers=[acb(z.real.mid(),z.imag.mid()) for z in row]
    err=noise(dt*sum(abs(z-h) for z,h in zip(row,centers)))
    poly=acb_poly(centers)
    result=[]
    for j in angles:
        z=acb(0,dt*j/2).exp()
        result.append(rect(poly(z)*z**start*dt+err+noise("1e-20")))
    return result

if __name__=="__main__":
    S.integrate=integrate
    certify()
    for i in range(7):
        K=kernel(arb(get(source.files[i][0])["center"]))
        T=groups(i)
        result=[]
        for a in split[::2]:
            f,g,h=panel(a,K,T)
            if not result:
                result.append(f)
            else:
                need(all(unrect(x).overlaps(unrect(y)) for x,y in zip(f,result[0])),"full wave")
            result.extend([g,h])
        old=get("wave"+str(i))
        need(all(unrect(x).overlaps(unrect(y)) for r,s in zip(result,old,strict=True)
                 for x,y in zip(r,s,strict=True)),"integration")
        record("sum"+str(i),result)
        print(i,"identity and integration checks passed",flush=True)
