"""Post-test deductions from sealed hypotheses. No class key or new queries.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error infer.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind reflection and local recovery on class number three fields
OFF-FRAME: supplied integer scales, gamma family and coprime products
"""
import json,sys
from pathlib import Path
from hashlib import sha256
from flint import arb,ctx
from infer import orient,need,box,U


def test(z):
    # At most one sign and scale per surviving unramified degree-two fit?
    probes = []
    keep = []
    for h in z["hits"]:
        a,b,c = [arb(l).union(arb(u))/U for l,u in h["local"]]
        defect = c-2*a*b+a**3
        if defect.contains(0):
            keep.append(h)
        v = arb(3)**-16
        rem = (3*v)**4/(1-3*v)
        ratio = 1+a*v+b*v**2+c*v**3+arb(0,rem.upper())
        probes.append(dict(law=[h["d"],h["sign"]],defect=box(defect),ratio=box(ratio)))
    gaps = [max(x["ratio"][0]-y["ratio"][1],y["ratio"][0]-x["ratio"][1])
            for i,x in enumerate(probes) for y in probes[:i]]
    return dict(probes=probes,min_gap=min(gaps,default=None),hits=keep)


def post():
    ctx.prec=336
    raw=Path("result.json").read_bytes()
    need(sha256(raw).hexdigest()=="c78f24d961261af80a55430d0de899073d6ed44b68021e31db12f970ee3147fb","frozen")
    rows = []
    for v in json.loads(raw)["records"]:
        f,g = [test(v[k]) for k in ("initial","angular")]
        rows.append(dict(initial=f,angular=g,conditional=orient(f,g)))
    return dict(scale=U,records=rows)


if __name__=="__main__":
    v=post()
    path=Path("extra.json")
    if sys.argv[1:]==["--check"]:
        need(v==json.loads(path.read_text()),"drift")
    else:
        need(not sys.argv[1:],"args")
        with path.open("x") as f:
            f.write(json.dumps(v,indent=1)+"\n")
    for z in v["records"]:
        print([len(z[k]["hits"]) for k in ("initial","angular")],
              [z[k]["min_gap"] for k in ("initial","angular")])
