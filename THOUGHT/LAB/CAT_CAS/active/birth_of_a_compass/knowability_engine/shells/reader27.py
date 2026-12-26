"""Apply just the sealed functional of each anonymous wave.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: question identity, analytic filter, signed measured quadratures.
VERIFICATION INPUTS: none. No pure templates, labels, recipes or true responses.
"""
from base27 import R,S,U,JMAX,EPS,read,save,pin,need,dot,up,nearest
from design27 import budget,envelope


def arm(d,form,t,packets):
    part=envelope(form,d,t["b"],t["r"])
    need(t==budget(part,d,t["b"],t["r"],t["J"],112),"rule")
    offset,filt=part[-2:]
    out=[]
    for row in packets:
        need(len(row)==JMAX+1,"record")
        n=t["J"]+1
        y=offset+sum(dot(c,z) for c,z in zip(filt[:n],row[:n],strict=True))/S
        word=nearest(y,U)
        out.append([word,t["bound"]+up(y-R(word)/U)])
    return out


def panel(f,design,w):
    d=f["d"]
    need(d==design["d"]==w["d"],"field")
    results={}
    for name,v in design["specs"].items():
        if v is None:
            results[name]=dict(status="outside prefix")
        else:
            form=f["tasks"][name]["shell"]["formula"]
            a=v["first"]["112"]
            base=arm(d,form,v["baseline"],w["packets"])
            if a is None:
                results[name]=dict(status="too wide",baseline=base)
                continue
            calls=arm(d,form,a,w["packets"])
            need(all(e<=EPS for x,e in calls),"rounding reserve")
            results[name]=dict(status="issued",baseline=base,bounds=calls)
    print(d,{k:r["status"] for k,r in results.items()})
    return dict(d=d,results=results)


if __name__=="__main__":
    d,w,f=map(read,("design","waves","geometry"))
    need(w["design"]==pin("design.json") and d["geometry"]==pin("geometry.json")
         and w["unit"]==S and d["program"]==pin("design27.py") and d["units"]==pin("base27.py"),"pins")
    evidence=[panel(*a) for a in zip(f["panels"],d["panels"],w["panels"],strict=True)]
    save("calls",dict(panels=evidence,program=pin("reader27.py"),waves=pin("waves.json"),
                      design=pin("design.json")))
