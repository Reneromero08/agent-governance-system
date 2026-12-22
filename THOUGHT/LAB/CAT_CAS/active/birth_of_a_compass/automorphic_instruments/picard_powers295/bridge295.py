"""Post-trial test of the degree-two spatial Hecke sum in the Mellin integral.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh bridge295.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict withheld prime powers from square-free odd modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 54.15 <= r < 56.15
OFF-FRAME: numerical parity transfer and a conditional Mellin continuation
"""
from math import pi,log
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import roots_legendre,loggamma

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from measure290 import Grid,Kernel,ctx,fold
from design282 import pin,check,save


def spatial(g,k,c,y,z):
    # Late folding is necessary below the inversion height.
    fields = [fold(z.real,z.imag,float(h)) for h in y]
    x,u,v = (np.concatenate(t) for t in zip(*fields))
    out = np.empty_like(v)
    for start in range(0,len(x),384):
        sl = slice(start,start+384)
        out[sl] = v[sl]*((g.cosines(x[sl],u[sl])*k(np.outer(v[sl],g.freq)))@c)
    return out.reshape(len(y),len(z)).sum(axis=1)


def integrate(g,r):
    k = Kernel(r)
    h = r/(36*pi)
    c,_ = g.solve(k,(.97*h,1.07*h,.66))
    x,w = roots_legendre(224)
    t = (1+x)*log(20)/2
    y = np.r_[np.exp(t),.8,1.25]
    p = 2+1j
    # 0..4 and 0..24 represent all Gaussian residue classes for p and p^2.
    origin = np.zeros(1,dtype=complex)
    raw = spatial(g,k,c,y,origin)
    high = spatial(g,k,c,5*y,origin)
    middle = spatial(g,k,c,y,np.arange(5)/p)
    low = spatial(g,k,c,y/5,np.arange(25)/(p*p))
    transformed = (high+middle+low)/5
    s = .5+1j
    scale = np.exp(pi*r/2-2*s*np.log(pi)+loggamma(s+.5j*r)+loggamma(s-.5j*r))
    def mellin(f):
        v = (w*np.cos(2*t))@f[:-2]*log(20)/scale
        return [float(v.real),float(v.imag)]
    return dict(raw=mellin(raw),transformed=mellin(transformed),omit_middle=mellin((high+low)/5),
                inversion_error=float(abs(transformed[-1]-transformed[-2])))


def run():
    inputs = {p:pin(p) for p in ("centers295.json","odd295.json","even295.json","bridge295.py")}
    ctx.prec,ctx.threads = 448,1
    centers = json.loads(Path("centers295.json").read_bytes())
    g = Grid(30,57)
    output = [integrate(g,r) for r in centers]
    # No forecasts or even coefficient records used until all integrals exist.
    odd = [o for o in json.loads(Path("odd295.json").read_bytes())["rows"] if "fits" in o]
    even = json.loads(Path("even295.json").read_bytes())["rows"]
    for r,u,o,v in zip(centers,output,odd,even,strict=True):
        check(r==o["r"]==v["r"],"binding")
        a = o["fits"][0]["values"][0]
        ref = complex(*v["fits"][1]["axis"][1]["L"])
        u.update(r=r,raw_error=abs(complex(*u["raw"])-ref),
                 error=abs(complex(*u["transformed"])-a*ref),
                 omission_error=abs(complex(*u["omit_middle"])-a*ref))
    for key in ("raw_error","inversion_error","error","omission_error"):
        print(key,min(u[key] for u in output),max(u[key] for u in output))
    save("bridge295.json",dict(inputs=inputs,rows=output))


if __name__=="__main__":
    run()
