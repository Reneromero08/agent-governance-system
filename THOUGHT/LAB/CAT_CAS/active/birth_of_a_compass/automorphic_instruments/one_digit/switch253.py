"""Replay pilot-only routing between two precommitted policies after grading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh switch253.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
import json
from pathlib import Path

from cube253 import lookup
from peel227 import digest,encoded,lock,mode,need,save
from predict253 import N

SOURCE = ("budgets253.json","forecasts253.json","coverage253.json","repair253.json",
          "grades253.json","coverage253.py","predict253.py","repair253.py","cube253.py")


def branch(raw):
    # This choice sees only the pilot price. It never sees a reference
    # or the level index. The rule itself was proposed after grading.
    return "raw" if raw == 0 else "transport"


def replay():
    data = {name:digest(lock(name)) for name in SOURCE}
    data["switch253.py"] = digest(Path(__file__).read_bytes())
    def rows(key):
        return json.loads(lock(key+"253.json"))["rows"]
    budgets,forecasts,cover,base,fix = map(rows,("budgets","forecasts","coverage","grades","repair"))
    need(len(budgets)==len(forecasts)==380 and len(cover)==len(base)==len(fix)==76,"Dimensions")
    cases = {}
    for decision,ticket in zip(budgets,forecasts,strict=True):
        chosen = branch(decision["raw"])
        depth = decision[chosen]
        arm = ticket["arms"][chosen]
        need(depth==arm["bits"] and depth is not None,"Ticket")
        i = ticket["i"]
        trial = cases.setdefault(ticket["pattern"],[])
        need(i==len(trial),"Identity")
        trial.append(dict(level=i,branch=chosen,depth=depth,readings=arm["readings"],bits=arm["extra"]))
    # Grade a Cartesian outer bound on both prices. No assumption of
    # independent realizability is needed to certify the cheaper tier.
    envelope = []
    for i,(row,r) in enumerate(zip(cover,fix,strict=True)):
        ranges = row["bounds"]
        possible = set()
        for a in range(ranges["raw"][0],ranges["raw"][1]+1):
            x,y = ranges[branch(a)]
            possible.update([0] if a==0 else range(x,y+1))
        envelope.append(dict(level=i,lo=min(possible),hi=max(possible),
                             covered=lookup(r["cost"],min(possible))=="pass"))
    summary = {}
    for pattern,test in cases.items():
        counts = Counter()
        for row,v,w,c in zip(test,base,fix,envelope,strict=True):
            b,k = row["depth"],row["branch"]
            need(c["lo"]<=b<=c["hi"] and row["bits"]==b*N and
                 row["readings"]==(1+int(b>0))*N,"Purchase")
            for tag,z in (("original",v),("repaired",w)):
                arm = z["pilots"][pattern][k]
                need(arm["depth"]==b and arm["robust"]==lookup(z["cost"],b),"Grade")
                for metric,status in (("actual",arm["point"]["state"]),("robust",arm["robust"])):
                    counts[tag+"_"+metric+"_"+status]+=1
        summary[pattern] = dict(counts=counts,bits=sum(x["bits"] for x in test),
                                readings=sum(x["readings"] for x in test))
    bounds = [N*sum(row[k] for row in envelope) for k in ("lo","hi")]
    return dict(inputs=data,scope="Retrospective policy on frozen 253 tickets",
                cases=cases,summary=summary,bounds=bounds,envelope=envelope,
                covered=sum(r["covered"] for r in envelope))


if __name__=="__main__":
    result = replay()
    print(result["summary"]["random"])
    print("Any pilot",result["bounds"],result["covered"])
    save("switch253.json",encoded(result),mode())
