"""Post-score control. Is nonzero response alone enough to pick a useful probe?
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: anonymous single-factor rows only for the first-live rule.
VERIFICATION INPUTS: frozen forecast enclosures, independent measurements and bounds.
"""
from data24 import EPS,S,TOL,read,need,save,pin,dot
from reader import decoder,ordinary,answer,Q


def screen(obs):
    # Reject a certified nonzero claim unless a calibration entry excludes zero.
    def active(row):
        return any(abs(v)>1 for v in row)
    return [active(a) and active(b) for a in obs["X"] for b in obs["Y"][:12]]


def test(obs,cert,scores,truth,packets):
    flags=screen(obs)
    index=flags.index(True)
    actual=[r for b in truth["products"] for r in b[:12]]
    future=[r for b in truth["products"] for r in b[12:]]
    candidates=[r for b in cert["rows"] for r in b[:12]]
    tasks=[r for b in cert["rows"] for r in b[12:]]
    H=[ordinary(h) for h in obs["H"]]
    H[0]["e"]=[0]*len(H[0]["e"])
    hit=miss=false=0
    for f,(lo,hi) in zip(flags,scores["gaps"],strict=True):
        need(lo>2*EPS or hi<=2*EPS,"pair undecided")
        hit+=int(f and lo>2*EPS)
        miss+=int(not f and lo>2*EPS)
        false+=int(f and hi<=2*EPS)
    dec=decoder(H,candidates[index],tasks)
    lower=scores["gaps"][index][0]
    upper=scores["gaps"][index][1]
    # Counterfactual replay on the direct measurements. Use a fixed positive
    # 5-grid-unit perturbation. The uniform certificate covers either sign.
    good=0
    for w,packet in zip(truth["weights"],packets,strict=True):
        total=sum(w)
        h=dot(w,actual[index])
        u=S//(1<<36)
        z=((2*h+u*total)//(2*u*total)+5)*u
        need(abs(z*total-h)+total<=total*EPS,"counterfactual measurement")
        ans=answer({"decoder":dec},packet["H"],z)
        for r,a in zip(future,ans,strict=True):
            if a is not None:
                need(abs(dot(r,w)-total*a)+total<=total*TOL,"answer")
                good+=1
    return dict(index=index,yes=hit,miss=miss,false=false,lower=lower,upper=upper,
                count=dec["certified"] if dec else 0,good=good,
                max_error=max(dec["errors"]) if dec else None,denominator=Q*S)


if __name__=="__main__":
    records=["calibration","forecasts","scores","truth","packets"]
    rows=[test(*group) for group in zip(*(read(k)["panels"] for k in records),strict=True)]
    print(rows)
    save("simple",dict(rows=rows,inputs=[pin(k+".json") for k in records],code=pin("simple24.py")))
