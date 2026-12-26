"""Score frozen predictions after release and recompute signed affine readouts.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from common import read,pin,save,check,T,U,O
from fractions import Fraction as Q


def score():
    answer=read("answers")
    signals=read("observed")
    truth=read("truth")
    rules=read("filters")
    check(answer["observed"]==pin("observed")==truth["observed"],"wire")
    check(signals["filters"]==pin("filters"),"frozen decoder")
    out={}
    for tag,rule in rules["panels"].items():
        rows=[]
        plan=rule["plan"]
        costs=plan["limits_e15"]
        peak=[0,0]
        for label,observed,predicted in zip(truth["panels"][tag]["labels"],
                 signals["panels"][tag],answer["panels"][tag],strict=True):
            values=list(map(Q,label["mass"]))
            check(min(values)>=0 and sum(values)==1,"mass")
            summary=dict(case=label["case"])
            for j,mode in enumerate(("clean","stress")):
                x=[Q(1)]+[Q(v,U) for v in observed[mode]]
                errors=[]
                for w,y,z,f in zip(values,predicted[mode],costs,plan["forms"],strict=True):
                    raw=sum(a*b for a,b in zip(x,f,strict=True))/T
                    check(Q(-1,2)<=raw*O-y<Q(1,2),"readout verification")
                    error=abs(Q(y,O)-w)
                    check(error<=Q(z,10**15),"breach")
                    errors.append(-(-(error*10**15)//1))
                summary[mode+"_max_e15"]=max(errors)
                peak[j]=max(peak[j],max(errors))
            rows.append(summary)
        expected={"first","second","third","last","tiny","dense"}
        if tag!="walk":
            expected.add("character")
        check({q["case"] for q in rows}==expected and len(rows)==len(expected),"coverage")
        out[tag]=dict(rows=rows,peak_e15=peak,shares=6*len(rows),sites=len(plan["sites"]))
        print(tag,out[tag]["shares"],"signed outputs, clean and stress peaks",peak)
    return out


if __name__=="__main__":
    save("grade",score())
