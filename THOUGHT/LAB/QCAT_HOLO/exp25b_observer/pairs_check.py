"""Follow-up diagnostic only. Hold all other rows at the same nonzero loan."""
from time import perf_counter
START = perf_counter()
from pathlib import Path
import json
import sys
from models import HOME, PLAN, Q, check, load, get_data, raw, sha, peak, put, t
from observe import B, data_for, same, run_loan


def item(val,i):
    return dict(logits=val[1][i].tolist(),choice=int(val[1][i].argmax()),
                raw=val[2],q16=val[3],delta_sha=sha(raw(val[0][i])))


@t.no_grad()
def contrast():
    rows = []
    for name in json.loads(PLAN.read_bytes())["holdouts"]:
        blocks=json.loads((HOME/("observations-"+name+".json")).read_bytes())["data"]["blocks"]
        tag="-".join(name.split("-")[:2])
        model=None
        for block in blocks:
            choices=[bytes.fromhex(c["answers"]) for c in block["draws"]]
            for i,votes in enumerate(zip(*choices)):
                if len(set(votes))==1:
                    continue
                if model is None:
                    original=get_data(tag)
                    model,_=load(tag,original)
                    x,y,loans=data_for(name,original)
                k=block["start"]
                j=k+i
                u=x[k:k+B]
                base=loans[0][k:k+B]
                ref=run_loan(model,u,base)
                check(int(ref[1][i].argmax())==votes[0],"base")
                other=t.arange(B)!=i
                trials=[]
                for n,v in enumerate(votes):
                    loan=base.clone()
                    loan[i]=loans[n][j]
                    before=sha(raw(loan))
                    value=run_loan(model,u,loan)
                    check(sha(raw(loan))==before,"caller changed")
                    check(same(ref[0][other],value[0][other]) and same(ref[1][other],value[1][other]),
                          "effects outside selected row")
                    r=item(value,i)
                    check(r["choice"]==v,"decision drift")
                    alone=item(run_loan(model,x[j:j+1],loans[n][j:j+1]),0)
                    trials.append(dict(draw=n+1,loan_q16=(loan[i]*Q).long().tolist(),
                                       batch_input_sha256=before,batch=r,alone=alone))
                rows.append(dict(panel=name,row=j,tokens=x[j].tolist(),label=int(y[j]),trials=trials))
    return rows


if __name__=="__main__":
    path=HOME/"nonzero.json"
    rows=contrast()
    if sys.argv[1:]==["--record"]:
        put(path,dict(source=sha(Path(__file__).read_bytes()),rows=rows,
                      wall_s=perf_counter()-START,peak_MiB=peak()))
    saved=json.loads(path.read_bytes())
    check(saved["source"]==sha(Path(__file__).read_bytes()) and saved["rows"]==rows,"diagnostic drift")
    for r in rows:
        print(r["panel"],r["row"],r["label"],
              [[v[k]["choice"] for v in r["trials"]] for k in ("batch","alone")],
              all(v[k]["raw"] and v[k]["q16"] for k in ("alone","batch") for v in r["trials"]))
    print("seconds",perf_counter()-START)
