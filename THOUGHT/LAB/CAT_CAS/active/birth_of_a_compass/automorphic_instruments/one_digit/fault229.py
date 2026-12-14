"""Verify one long return near a collision, then two four-query counterexamples with an extra prime.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh fault229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes
"""

from flint import arb,acb,ctx
from peel227 import HERE,digest,encoded,mode,need,save

# In order: d on 1+i, a on 2+i, b on 2-i, optional e on 3, common gain.
BASE = ("0","1","-1","0","1")
EXAMPLES = {
    "seventh":(840,("0.01","1.1150205008348579","-1.0061727991254823","0",
                    "1.0005741091720532")),
    "half_plus_three":(60,("0.0000861374170469","1.0548712502955635",
                           "-1.2151377883107390","1","0.9995999143897993")),
    "return_plus_three":(120,("0.0096725677143852","1.1651592132635087",
                              "-1.2210865749678865","1","1.0001500552931175"))
}


def read(parameters,site,count):
    weights = list(map(arb,parameters[:count]))
    g = arb(parameters[-1])
    need(g>0 and all(abs(x)<2 for x in weights),"Free local ranges")
    t = arb.pi()*site/(60*arb(5).sqrt().log())
    v = acb(1)
    for p,a in zip((acb(1,1),acb(2,1),acb(2,-1),acb(3))[:count],weights,strict=True):
        z = (-acb(6,t)*abs(p).log()-acb(0,12)*p.arg()).exp()
        v *= 1-a*z+z*z
    return g/abs(v)


def ticks(v):
    return [int((v*10**18).lower().floor().unique_fmpz()),
            int((v*10**18).upper().ceil().unique_fmpz())]


def run(write):
    ctx.threads = 1
    ctx.prec = 192
    rows = {}
    for name,(fourth,w) in EXAMPLES.items():
        count = 3 if name=="seventh" else 4
        sites = (0,40,80,fourth)
        def gap(j):
            return abs(read(w,j,count)/read(BASE,j,count)-1)
        d = [gap(j) for j in sites]
        need(max(b.upper() for b in d)<arb(1)/100000,"No common reports")
        shift = max(abs(arb(u)-arb(v)).lower() for u,v in zip(w[1:3],BASE[1:3],strict=True))
        need(shift>arb(6)/100,"No target separation")
        other = (120,) if count==3 else (286,572,858,1144)
        peak = max(gap(j).lower() for j in other)
        need(peak>arb(21)/10**6,"No separating query")
        rows[name] = dict(weights=w,sites=sites,relative=[ticks(v) for v in d],
                          target_gap_floor=ticks(shift)[0],extra_sites=other,
                          extra_floor=ticks(peak)[0])
        print(name,rows[name]["relative"],"extra ppm",float(peak)*1e6)
    phases = {}
    for k in range(1,17):
        c = 1-(2*k*arb(2).log()/arb(5).log()).cos_pi()
        need(c>0,"Coincident phase")
        phases[k] = dict(contrast=ticks(c),radius=ticks(50/(99999*c)))
    src = {n:digest((HERE/n).read_bytes()) for n in ("fault229.py","ANGULAR_PLAN229.md")}
    save("fault229.json",encoded(dict(inputs=src,base=BASE,witnesses=rows,
                                      returns=phases,unit="1e-18")),write)


if __name__=="__main__":
    run(mode())
