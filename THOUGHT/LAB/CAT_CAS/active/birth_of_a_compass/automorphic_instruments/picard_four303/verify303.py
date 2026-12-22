"""Grade sealed high modes against the old forecasts. Check a separate orbit identity.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify303.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discriminate shared branch laws using a fourth arithmetic moment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: held-out 32045 shell at the 18 Study 302 locations
OFF-FRAME: conditional comparison of two specified numerical moment models
"""
import json,sys,hashlib
from itertools import product
from math import prod,cos,atan2,fsum,ulp
from pathlib import Path
from centers303 import centers

OLD=Path("../picard_gas302")
EPS=1e-4
MODELS=("two","three")
P=(2+1j,3+2j,4+1j,5+2j)


def read(path):
    return json.loads(Path(path).read_bytes())


def pin(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(ok,why):
    if not ok:
        raise ValueError(why)


def address(z):
    return tuple(sorted((int(abs(z.real)),int(abs(z.imag))),reverse=True))


def walsh(coefs):
    # Choose one element per global reflection pair.
    data={}
    for tail in product((1,-1),repeat=3):
        s=(1,)+tail
        z=prod(p if u==1 else p.conjugate() for p,u in zip(P,s,strict=True))
        data[s]=coefs[address(z)]
    check(len(set(address(prod(p if u==1 else p.conjugate() for p,u in zip(P,s,strict=True)))
                  for s in data))==len(coefs)==8,"bijection")
    def h(t):
        return fsum(prod(s[i] for i in t)*v for s,v in data.items())/8
    heads=[(h(()),h(range(4)))]
    for i in (1,2,3):
        heads.append((h((0,i)),h([j for j in (1,2,3) if j!=i])))
    values=[a*b for a,b in heads]
    # If each raw amplitude is allowed EPS of movement, each H moves at most EPS.
    budget=[EPS*(abs(a)+abs(b)+EPS) for a,b in heads]
    results=[]
    for j in range(1,4):
        results.append(dict(product=values[j],fee=budget[j],
            residual=[abs(values[0]-k*values[j]) for k in (1,2)],
            allowed=[budget[0]+k*budget[j] for k in (1,2)]))
    return dict(lhs=values[0],fee=budget[0],pairs=results,coefficients=heads)


def common(boxes):
    return [max(x[0] for x in boxes),min(x[1] for x in boxes)]


def grade(pred,y,shift):
    delta=pred["three"]-pred["two"]
    # The archive stores |d| directly, but the two forecasts round b+d and b+2d.
    scale=max(abs(pred["two"]),abs(pred["three"]),pred["separation"])
    check(abs(delta)>2*EPS and abs(pred["separation"]-abs(delta))<=2*ulp(scale),"separation")
    k=[1+(v-pred["two"])/delta for v in y]
    box=common([[t-EPS/abs(delta),t+EPS/abs(delta)] for t in k])
    models=[pred["two"],pred["three"],pred["two"]-delta,shift["two"],shift["three"]]
    err=[[abs(v-m) for v in y] for m in models]
    verdict=[name for j,name in enumerate(MODELS) if max(err[j])<=EPS and min(err[1-j])>EPS]
    return dict(packet=pred["packet"],m=pred["m"],two=models[0],three=models[1],
                observed=y,spread=abs(y[0]-y[1]),slope=delta,moment=k,band=box,
                radius=EPS/abs(delta),errors=err,call=verdict[0] if verdict else "open")


def run():
    sh=read("fixed303.json")
    check(pin("fixed303.json")=="6bb042e2e2fc8ad48518ab38be3dffca2488963ceb99973f2b7cc094ac144a41","shell seal")
    check(all(pin(Path("..")/p)==h for p,h in sh["inputs"].items()),"integrity")
    check(len(set(sh["denied"]))==10 and "four302.json" in sh["denied"],"guard")
    check(pin(OLD/"four302.json")=="8fa76927fe9498bf4c1ad7f2ba9290c15e87c82b6df02feae8b4ea3a4ffe9251","prior")
    frozen=read(OLD/"four302.json")
    check(frozen["observed"] is False and frozen["source"]==pin(OLD/"pred302.json"),"provenance")
    order=read(OLD/"audit302.json")["order"]
    check(sorted(order)==list(range(36)),"packet coverage")
    forecast=frozen["forecasts"]
    check(len(forecast)==36 and sh["norm"]==frozen["target"]==32045,"target")
    loc=centers()
    check(read("centers303.json")==list(map(list,loc)),"locations")
    ad=list(map(tuple,sh["addresses"]))
    check(len(set(ad))==8 and all(a>b>0 and a*a+b*b==32045 for a,b in ad),"address")
    cases=[]
    grid=max(g[k] for g in sh["grids"] for k in ("gram","leak","blank"))
    maxima={k:max(v[k] for z in sh["rows"] for v in z) for k in ("residual","kernel","fast")}
    for i,(pair,row) in enumerate(zip(loc,sh["rows"],strict=True)):
        check([v["r"] for v in row]==list(pair),"row")
        data=[dict(zip(ad,g["coeff"],strict=True)) for g in row]
        spread=max(abs(data[0][k]-data[1][k]) for k in ad)
        channels=[]
        for j,m in enumerate((4,12)):
            packet=order.index(2*i+j)
            pred=forecast[packet]
            shift=forecast[order.index((2*i+j+2)%36)]
            check(m==pred["m"]==shift["m"] and packet==pred["packet"],"channel")
            ys=[fsum(2*c*cos(m*atan2(b,a)) for (a,b),c in z.items()) for z in data]
            channels.append(grade(pred,ys,shift))
        cases.append(dict(r=pair[0],rawSpread=spread,channels=channels,
                          common=common([x["band"] for x in channels]),walsh=list(map(walsh,data))))
    allc=[x for z in cases for x in z["channels"]]
    boxes=common([x["common"] for x in cases])
    primary=next(x for x in allc if x["packet"]==20)
    check(primary["m"]==4 and primary["slope"]!=0 and len(cases)==18,"primary")
    raw=max(z["rawSpread"] for z in cases)
    angular=max(x["spread"] for x in allc)
    valid=(grid<1e-9 and maxima["fast"]<1e-9 and maxima["residual"]<1e-6 and
           maxima["kernel"]<1e-7 and max(raw,angular)<EPS)
    totals={s:sum(all(x["call"]==s for x in z["channels"]) for z in cases) for s in MODELS}
    nulls=[sum(all(max(x["errors"][j])<=EPS for x in z["channels"]) for z in cases) for j in (2,3,4)]
    winner=primary["call"]
    passed=valid and totals.get(winner,0)>=17 and max(nulls)<=9
    ws=[p for z in cases for v in z["walsh"] for p in v["pairs"]]
    summary=dict(success=passed,valid=valid,levels=totals,primary=winner,nulls=nulls,
                 peak=maxima,basis=grid,raw=raw,angular=angular,intersection=boxes,
                 stressPass=[sum(p["residual"][j]<=p["allowed"][j] for p in ws) for j in (0,1)],
                 peakWalsh=[max(p["residual"][j] for p in ws) for j in (0,1)],
                 packets=[sum(x["call"]==m for x in allc) for m in MODELS],
                 peakErrorTwo=max(max(x["errors"][0]) for x in allc),
                 minErrorThree=min(min(x["errors"][1]) for x in allc))
    print(summary)
    print(primary)
    return dict(summary=summary,cases=cases,pins={str(p):pin(p) for p in (
        "fixed303.json","verify303.py","centers303.py",OLD/"four302.json",OLD/"audit302.json",
        OLD/"truth302.json",OLD/"pred302.json")})


if __name__=="__main__":
    raw=(json.dumps(run(),indent=1,allow_nan=False,sort_keys=True)+"\n").encode("ascii")
    out=Path("result303.json")
    if sys.argv[1:]==["--write"]:
        with out.open("xb") as f:
            f.write(raw)
    check(sys.argv[1:] in (["--write"],["--check"]) and out.read_bytes()==raw,"replay")
