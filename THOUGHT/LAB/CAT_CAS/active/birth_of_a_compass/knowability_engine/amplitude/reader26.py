"""One reading column in, normalized prime interval out.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: sealed real covector, signed raw quadratures, prime routing.
VERIFICATION INPUTS: none. No template source or grading functions imported.
"""
from base26 import R,S,U,EPS,JMAX,read,save,pin,need,dot,up,nearest
from design26 import model,radius


def fixed(d,t):
    j,k,r=(t[name] for name in ("J","k","r"))
    data=model(d,k,r)
    need(radius(d,k,r,data,36,j)==t,"instrument")
    _,_,_,offset,filt,_=data
    return offset,filt[:j+1]


def response(channel,row):
    offset,terms=channel
    return offset+sum(dot(c,v) for c,v in zip(terms,row[:len(terms)],strict=True))/S


def call(t,channel,record):
    z=response(channel,record)
    v=nearest(z,U)
    e=t["bound"]+up(z-R(v)/U)
    return [v,e]


def run(waves,params,route):
    d=waves["d"]
    need(params["d"]==d==route["d"],"field")
    study=params["designs"][1]
    need(study["bits"]==36,"bits")
    pick=study["chosen"]
    if pick is None:
        return dict(d=d,calls=None)
    channels=[pick]+[arm[i] for arm in study["arms"] for i in (0,1)]
    cols=waves["packets"]
    need(all(len(x)==JMAX+1 for x in cols),"heights")
    forecasts=[]
    for t in channels:
        c=fixed(d,t)
        bounds=[call(t,c,row) for row in cols]
        forecasts.append(dict(spec=t,intervals=bounds))
    main=forecasts[0]
    need(all(v[1]<=EPS for v in main["intervals"]),"reserve exceeded")
    # Zero amplitude gives the same response for every possible input.
    blank=call(pick,fixed(d,pick),[[0,0]]*(JMAX+1))
    print(d,"size",len(cols),"response radius",max(e for v,e in main["intervals"])/U,flush=True)
    return dict(d=d,calls=forecasts,erased=blank,transfer=[p[0] for p in route["tickets"][0]],
                withheld=[p[0] for p in route["tickets"][1]])


def main():
    design,release,routes=map(read,("design","waves","routes"))
    need(design["reader"]==pin("design26.py") and design["units"]==pin("base26.py")
         and design["routes"]==pin("routes.json") and release["design"]==pin("design.json")
         and release["unit"]==S,"seal")
    panels=[run(w,p,t) for w,p,t in zip(release["panels"],design["panels"],routes["panels"],strict=True)]
    save("calls",dict(panels=panels,reader=pin("reader26.py"),wave=pin("waves.json"),
                      design=pin("design.json")))


if __name__=="__main__":
    main()
