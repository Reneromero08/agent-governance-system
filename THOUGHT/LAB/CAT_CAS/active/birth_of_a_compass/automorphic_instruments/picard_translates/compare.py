"""Score frozen predictions against a direct Bessel sum on a separate grid.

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
import importlib.util
spec=importlib.util.spec_from_file_location("direct_radial","../picard_direction/spatial.py")
sp=importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)
sys.path.insert(0,str(Path("../picard_induction").resolve()))
from input import source
ctx.prec=336
def reference(i):
    f,_=source.energy(i)
    def value(z):
        c,b=f(z)
        return c+b
    groups={m:sum((value(z)*acb(z.conjugate())**4 for z in source.reps(m)),acb(0))
            for m in range(1,485)}
    groups={n:w for n,w in groups.items() if not w.is_zero()}
    r=arb(get(source.files[i][0])["center"])
    pts=list(sp.series(r,groups,[(arb(j)/64).exp() for j in range(257)]))
    need(pts[0].imag.contains(0),"reflection")
    full=[]
    for j in angles:
        z=acb(0,arb(j)/128).exp()
        v=pts[0].real+2*sum((p*z**k).real for k,p in enumerate(pts[1:],1))
        full.append(v/64+ball("1e-20"))
    windows=get("sum"+str(i))
    need(all(unrect(h).overlaps(acb(v)) for h,v in zip(windows[0],full,strict=True)),"full")
    traces=[]
    for a,row in zip(split,windows[1:],strict=True):
        lam=value(complex(*a))
        n=norm(a)
        need(abs(lam)<arb(n).sqrt()+1/arb(n).sqrt(),"outer")
        traces.append(box(lam))
        for j,h,v in zip(angles,row,full,strict=True):
            x=phase(a)*acb(0,-arb(n).log()*j/4).exp()/arb(n).sqrt()
            need(unrect(h).overlaps(v*(1-x*lam+x*x)),"factor "+str((i,a,j)))
    print(i,"679 integrals overlap",flush=True)
    return dict(traces=traces,full=[box(v) for v in full])
if __name__=="__main__":
    need(Path("predictions.sha256").exists(),"missing seal")
    record("reference",[reference(i) for i in range(7)])
