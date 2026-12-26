"""Grade the sealed calls only after verifying packet membership and noise.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from archive import read,save,pin,need,S,E
from fractions import Fraction as F
from collections import Counter

T=1<<24
PRED="c7e875f0631d0ffd3f0a6ba5c92659af3e097b5111901421bda8e425ca3286f2"


def run():
    need(pin("calls.json")==PRED,"prior predictions")
    calls=read("calls")["calls"]
    packets=read("recordings")
    questions=read("questions")
    menu=read("../entropy/menu")
    groups=read("../entropy/groups")["groups"]
    mapped=[[next(j for j,g in enumerate(row["parts"]) if i in g)
             for i in range(len(menu[p][0]))] for p,row in enumerate(groups)]
    checks=read("verified21")["results"]
    out=[]
    for p in range(2):
        counts={k:Counter() for k in ("five","four","full","principal","imag","real","random")}
        worst=F(0)
        binding=contrasts=errors=atoms=0
        markers=set()
        tags=mapped[p]
        for (n,data),(kind,recipe),result in zip(packets,read("hidden"),calls,strict=True):
            if p!=n:
                continue
            ids=[i for i,_ in recipe]
            present=set(tags[i] for i in ids)
            need(min(v for _,v in recipe)>0 and len(set(ids))==len(ids),"weights")
            flag=(kind,ids[0] if kind=="atom" else sum(1<<i for i in present))
            need(flag not in markers,"duplicate")
            markers.add(flag)
            if kind=="atom":
                need(len(ids)==1,"atom")
                atoms+=1
            else:
                need(set(ids)=={i for i,g in enumerate(tags) if g in present},"members")
            den=sum(w for _,w in recipe)
            for t,site in enumerate(menu[p]):
                off=[abs(den*data["full"][2*t+d]-sum(w*site[i][d] for i,w in recipe))+den
                     for d in (0,1)]
                need(E**2*sum(x*x for x in off)<=(den*S)**2,"legal disk")
            for j,m in enumerate(questions["cuts"]):
                bits={m>>g&1 for g in present}
                if len(bits)!=1:
                    continue
                target=bits.pop()
                for name,c in counts.items():
                    call=result[name][j]
                    c["defer" if call is None else "correct" if call==target else "wrong"]+=1
                # Retain records and rotate group identities after acquisition.
                wrong_order=[(g+1)%6 for g in range(6)]
                vals=data["five"]+[T-sum(data["five"])]
                swap=int(2*sum(v for v,l in zip(vals,wrong_order) if m>>l&1)>T)
                binding+=int(swap!=target)
            mass=[sum(w for i,w in recipe if tags[i]==j) for j in range(6)]
            for q,answer in zip(questions["contrasts"][p],result["signed"],strict=True):
                need(len(q)==6 and max(map(abs,q))<=127,"contrast")
                truth=sum(u*v for u,v in zip(mass,q))
                delta=abs(F(truth,127*den)-F(answer,127*T))
                need(delta<=F(checks[p]["aggregate"]["five"]["joint"]),"joint guarantee")
                errors+=int(delta>=F(1,8192))
                worst=max(worst,delta)
                contrasts+=1
        need(atoms==len(tags) and len(markers)==atoms+63,"exhaustive")
        row=dict(scores={k:dict(val) for k,val in counts.items()},binding_errors=binding,
                 signed=contrasts,max_error=str(worst),bad=errors,packets=len(markers))
        print(p,row,"worst",float(worst),flush=True)
        out.append(row)
    save("grades",dict(panels=out,predictions=PRED,truth=pin("hidden.json")))


if __name__=="__main__":
    run()
