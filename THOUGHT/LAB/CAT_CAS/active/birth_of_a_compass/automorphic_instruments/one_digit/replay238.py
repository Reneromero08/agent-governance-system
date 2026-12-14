"""Revisit the earlier 236 refusals at the positions actually used, then Fresh 12.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q

from bound235 import load,pins
from rate237 import samples
from blind236 import packets
from ask238 import prefix_only,history
from predict238 import ticks,after,decode,forecast
from grade238 import check_shared
from peel227 import encoded,mode,save,need

SRC = ("replay238.py","rate237.py","predict238.py","ask238.py","expose238.py",
       "repeat236.json","panel236.json","panel235.json","bound235.json","bound236.json",
       "blind236.py","confirm236.json","grade238.py","witness236.py","peel227.py")


def trial(row,idx,ds,readers,stress):
    a,x,y,bank = row
    base,paid = prefix_only((a,x,y,[bank[j] for j in idx]),readers,ds,idx,stress,False)
    t,w = history(base,paid,ds,"sign")
    need("chosen" in t,"Expected an earlier refusal")
    if t["shared"]:
        check_shared(w,t["shared"],"sign")
    wins = []
    for k,j in enumerate(t["menu"]):
        z = ticks(bank[j],ds[j],stress)
        answer = decode(after(w,ds[j],z),"sign")
        need(answer in (0,1) and (answer or Q(t["scores"][k])<=0),"Bad sign")
        if answer:
            wins.append(j)
    t["wins"] = wins
    return t,w


def revisit(rows,calls,prior,ds,readers,stress):
    out = []
    for i in prior["withheld"]:
        arms,(yes,no) = calls[i]
        t,w = trial(rows[i],arms,ds,readers,stress)
        need(t["m"]==[yes[-1],no[-1]],"Baseline mismatch")
        out.append(t)
    n = len(out)
    return dict(ask=n,hits={k:sum(t[k] in t["wins"] for t in out)
                             for k in ("chosen","box","clean","reply")},
                guaranteed=sum(max(map(Q,t["scores"]))>0 for t in out),
                box_guaranteed=sum(max(map(Q,t["boxes"]))>0 for t in out),
                shared=sum(bool(t["shared"]) for t in out),
                oracle=sum(bool(t["wins"]) for t in out),
                uniform=str(Q(sum(len(t["wins"]) for t in out),6)),
                improved=[i for i,t in zip(prior["withheld"],out) if t["chosen"] in t["wins"]])


def run(write):
    data,calls = samples()
    panel,old = load("panel236.json"),load("panel235.json")
    for k in ("balanced","ordinary","picard"):
        data[k] = list(packets(panel,old,k))
    prior = load("confirm236.json")["stats"]
    ds,readers = load("bound236.json")["options"],load("bound235.json")["readers"]
    stats = {}
    for k,rows in data.items():
        stats[k] = {}
        for label in ("clean","pressure"):
            r = revisit(rows,calls[k][label],prior[k][label],ds,readers,label=="pressure")
            stats[k][label] = r
            print(k,label,r,flush=True)
    t,w = trial(data["normal"][12],[1,2],ds,readers,False)
    t["forecasts"] = {j:[[key,forecast(rows,ds[j])] for key,rows in w] for j in (6,7)}
    t["actual"] = {j:ticks(data["normal"][12][3][j],ds[j],False) for j in (6,7)}
    print("Fresh 12",t["chosen"],t["wins"],t["scores"])
    save("replay238.json",encoded(dict(inputs=pins(*SRC),stats=stats,fresh12=t)),write)


if __name__=="__main__":
    run(mode())
