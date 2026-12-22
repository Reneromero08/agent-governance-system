"""Forecast with public geometry only. No eigenfunction solve.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh guard298.py plan --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast which omitted Gaussian prime coordinates will transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 60.30 <= r < 62.30
OFF-FRAME: prospective numerical stability test under supplied automorphy
"""

from geometry298 import LO,HI,SCAN,FITS,PARITIES,TARGETS,NORMS,kernel,bank,frozen,fresh,dual,pin,np,pi


def run():
    plan = pin("PLAN298.md")
    knots = bank()
    probes = [kernel(r) for r in np.linspace(LO,HI,9)]
    evidence = []
    for parity in PARITIES:
        for m,q in ([SCAN]+FITS if parity=="odd" else FITS):
            blocks = frozen(m,q,parity,knots)
            leak = max(b.leak(k) for k in probes for b in blocks)
            test = fresh(m,q,parity)
            gauges = [dual(test,k)[1] for k in probes] if (m,q)!=SCAN else []
            evidence.append(dict(radius=m,parity=parity,width=len(blocks[0].free),
               removed=len(blocks[0].hidden),rows=[len(b.mask) for b in blocks],
               coupling=leak,gauges=gauges))
            print(parity,m,evidence[-1]["width"],evidence[-1]["rows"],leak,flush=True)
    labels = []
    for i,(norm,t) in enumerate(zip(NORMS,TARGETS,strict=True)):
        row = dict(norm=norm,target=t,radius=bool(norm**.5<=61.30*2**.5/(2*pi)))
        for p in PARITIES:
            v = [g for e in evidence if e["parity"]==p for g in e["gauges"]]
            worst = lambda key:max(g[key][i] for g in v)
            row[p] = dict(error=worst("error"),gain=worst("gain"),live=min(g["live"][i] for g in v),
                       yes=worst("error")<1e-6 and worst("gain")<1e4,
                       single=min(g["column"][i] for g in v)>1e-4)
        row["yes"] = all(row[p]["yes"] for p in PARITIES)
        row["single"] = all(row[p]["single"] for p in PARITIES)
        labels.append(row)
        print(norm,row["yes"],row["odd"]["yes"],row["even"]["yes"],row["single"],flush=True)
    live = min([row[p]["live"] for row in labels if row["yes"] for p in PARITIES],default=0)
    ok = live>.1 and max(x["coupling"] for x in evidence)<1e-8
    return dict(plan=plan,labels=labels,designs=evidence,minimum_live=live,ok=ok)
