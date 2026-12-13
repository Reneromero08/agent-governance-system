"""Freeze interventions, matched profile controls and separate rounding repairs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh queries222.py ask --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band222 import route, prior, options, require, preflight


def clip(args):
    import cell220
    from choose188 import blind_map
    import profile_compare220 as pc
    import sparse214 as sparse
    from shift212 import P

    preflight(args.write)
    prior.committed(*prior.SEALED,"profile")
    src = prior.pins("cell220.py","CELL220.md",*pc.SRC,*sparse.SRC)
    packets = prior.check("eleven.json")["packets"]
    _,rows = pc.merged({n:prior.check(n+".json") for n in pc.PARTS})
    jobs = [(i,p,s) for i,(p,s) in enumerate(zip(packets,rows,strict=True))
            if not s["abstained"] and s["fit"]["faults"]==["cell"]]
    contour = sparse.BoundedContour.build(1.50,1216) if jobs else None

    def repair(job):
        i,packet,s = job
        w = s["fit"]["weights"].copy()
        fixed = cell220.fixes(packet,w)
        require(fixed and max(fixed)<11,"Missing cell fault")
        for j,v in fixed.items():
            w[j] = v
        require(not cell220.fixes(packet,w) and s["fit"]["weights"][11:]==w[11:],"Clip drift")
        r,omega = s["r"],s["omega"]
        v,design = sparse.read(w,r,2*sparse.np.pi/omega,contour)
        require(design==s["grids"]["adaptive"],"Changed sampling")
        v[-1] -= sparse.corrections(w,r,omega)["primary"]
        clipped = dict(r=r,fit=dict(weights=w,faults=[]),forecasts=dict(primary=sparse.pairs(v)),
                       products={str(p):sparse.product(w[:P.index(p)+1]) for p in sparse.PROBES})
        return dict(packet=i,fixed={str(P[j]):x for j,x in fixed.items()},clip=clipped)

    args.workers = 1
    out = blind_map(repair,jobs,args)
    print("Cell-only corrections",[(t["packet"],list(t["fixed"])) for t in out])
    prior.finish("clip.json",src,args.write,rows=out,
                 scope="Separate forecast only. Preserve the primary dense wave, roots, radius and hidden weights.")


def run(args):
    require(1<=args.workers<=4,"Worker limit")
    with route(),patch.object(prior,"COMMON",(*prior.COMMON,"queries222.py")):
        if args.stage=="ask":
            import ask220
            ask220.run(args)
        elif args.stage=="clip":
            clip(args)
        else:
            import profile220
            import radius220
            def save(name,src,write,**payload):
                payload["scope"] = {
                    "profile.json":"Pre-registered primary rescue with fixed-column control. Search 8 to 224.",
                    "radius.json":"First open level under enlarged midpoint guide radii. No primary rescue credit."
                }[name]
                prior.finish(name,src,write,**payload)
            if args.stage=="profile":
                with patch.object(profile220,"finish",save):
                    profile220.run(args)
            else:
                with patch.object(radius220,"finish",save):
                    radius220.freeze(args)


if __name__=="__main__":
    run(options(__doc__,("ask","profile","clip","radius")))
