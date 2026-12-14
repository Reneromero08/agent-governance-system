"""Match the ideal oracle lower bound with a follow-up to the x recorder.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh feedback241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates
"""

from bound235 import load,pins
from forecast241 import P
from binding239 import xmap
from select240 import alphabet
from peel227 import mode,encoded,need,save

SRC = ("feedback241.py","screen241.json","oracle241.json","select240.py","binding239.py",
       "forecast241.py","read236.py","peel227.py")


def follow(links):
    # Build this schedule from the first lists alone. If the bit is insufficient,
    # request the full position. A request is allowed to specify the reply type.
    table = {}
    for i,seq in links:
        for w in seq:
            u = w[0]
            a = xmap(i,u)
            table.setdefault(alphabet(i,u),{})[i] = P[a][0]
    result = []
    for k,d in sorted(table.items()):
        if len(d)==1:
            answer = {p:0 for p in d}
            size = 1
        else:
            tiny = {p:int(v==0) for p,v in d.items()}
            size,answer = (2,tiny) if len(set(tiny.values()))==len(d) else (3,d)
        need(len(set(answer.values()))==len(d),"Unseparated answer")
        result.append(dict(message=k,size=size,targets=sorted(answer.items())))
    return result


def replay(r,o):
    plan = follow(r["links"])
    out = []
    for p in plan:
        k = p["message"]
        # Maximum number of same-message links surviving in a SINGLE exact oracle cell.
        lower = max(len(w) for bit,u,w,_ in o["possible"] if (bit,u)==k)
        need(lower==p["size"],"Open price on this transcript")
        out.append(dict(**p,lower=lower))
    sent = alphabet(r["p"],r["sent"][0])
    record, = [p for p in out if p["message"]==sent]
    need(r["p"] in dict(record["targets"]),"Wrong reply")
    return dict(worst=max(p["size"] for p in out),actual=record["size"],replies=out)


def run(write):
    screen = load("screen241.json")["results"]
    oracle = load("oracle241.json")["results"]
    d = {}
    for key,v in screen.items():
        need(not v["sign"],"Orientation unresolved")
        details = {i:replay(t["report"],oracle[key][i]) for i,t in v["details"].items()}
        d[key] = dict(details=details,n=v["n"],untouched=v["n"]-len(details),
                      asked=[int(i) for i,t in details.items() if t["actual"]>1])
        print(key,[(i,t["worst"],t["actual"]) for i,t in details.items()])
    save("feedback241.json",encoded(dict(inputs=pins(*SRC),results=d)),write)


if __name__=="__main__":
    run(mode())
