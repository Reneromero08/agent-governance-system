"""Select whole schedules and reprice every subset before shortening the message.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh slide266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from angle264 import geometry,verify,TARGET,UNIT,bounds
from joint266 import grade,read,higher,kernel,Family,SRC as BASE
from wire266 import packet,put,ANGLES
from swap265 import Search
from grade254 import load,check
from peel227 import need,mode,digest,encoded,save,lock

SRC = BASE+("SLIDE266.md","slide266.py","joint266.json","swap265.py","map265.py")


def shorten(p,idx):
    angles = [ANGLES[i] for i in idx]
    old = p["proof"]
    tail = put(len(idx),4)+"".join(put(t,8) for t in angles)
    j = 4+8*len(ANGLES)
    for h,r in enumerate(p["trace"]):
        if h<5 or h-5 in idx:
            tail += old[j:j+r["length"]]
        j += r["length"]
    need(j==len(old),"Alignment")
    return dict(time=p["time"],proof=tail)


def trim(m,t):
    p,q = t["packet"],t["check"]
    ids,angles,rows,_ = read(m,p["time"],p["proof"])
    need(tuple(angles)==ANGLES,"Packet order")
    trials = []
    for mask in range(1<<len(angles)):
        idx = [i for i in range(len(angles)) if mask>>i&1]
        packet0 = shorten(p,idx)
        extras = [[angles[i],rows[5+i]] for i in idx]
        bill,lines = verify(m,ids,rows[:5],extras)
        charge,tail = higher(m,ids,rows,lines,bill)
        mixed = {k:min(q["rows"][k]["joint"],2*v+charge) for k,v in lines.items()}
        diameter = min(bill["upper"],bounds(geometry(mixed)[0],UNIT)[1]+tail)
        sizes = [len(packet0["time"]),len(packet0["proof"]),63*len(ids),81]
        fee = sum(8*((b+7)//8) for b in sizes)
        trials.append(dict(first=fee,upper=diameter,subset=idx,sites=len(ids),
                           passes=diameter+2<=TARGET,fields=sizes))
    legal = [r for r in trials if r["passes"]]
    need(legal,"No repeat of full proof")
    best = min(legal,key=lambda r:(r["first"],r["upper"],r["subset"]))
    return dict(trials=trials,choice=best,packet=shorten(p,best["subset"]))


def run():
    old = load("wire266.json")
    check(old["inputs"])
    m = Search()
    H = kernel(m.m.f)
    def test(p,j):
        return dict(packet=p,removed=j,check=grade(m.m,H,p["time"],p["proof"]))
    first = test(old["packets"][-1],None)
    wins = [trim(m.m,first)]
    ids = read(m.m,first["packet"]["time"],first["packet"]["proof"])[0]
    log = []
    failures = 0
    while failures<2 and len(ids)>86:
        sets = {j:[i for i in ids if i!=j] for j in ids}
        prices = sorted((m.project(v,3)[0],j) for j,v in sets.items())
        finalists = [test(packet(m.m,sets[j]),j) for v,j in prices[:3]]
        best = min(range(len(finalists)),key=lambda i:(
                 finalists[i]["check"]["summary"]["joint"],finalists[i]["removed"]))
        winner = finalists[best]
        ids = sets[winner["removed"]]
        if winner["check"]["summary"]["deliver"]:
            wins.append(trim(m.m,winner))
            failures = 0
        else:
            failures += 1
        print("Winner",len(ids),best,winner["removed"],failures,flush=True)
        log.append(dict(prices=prices,finalists=finalists,winner=best))
    index = min(range(len(wins)),key=lambda i:(
        wins[i]["choice"]["sites"],wins[i]["choice"]["first"],wins[i]["choice"]["upper"]))
    earliest = min(range(len(wins)),key=lambda i:wins[i]["choice"]["first"])
    p = wins[index]["packet"]
    late = grade(m.m,H,p["time"],p["proof"])
    z = late["summary"]
    need(z["first"]==wins[index]["choice"]["first"] and z["deliver"] and
         z["joint"]==wins[index]["choice"]["upper"],"Unsent dependency")
    s = dict(winner=index,least_bits=earliest,count=z["count"],upper=z["joint"],
             changed=sum(r["winner"]!=0 for r in log),first=z["first"],repeat=z["repeat"],
             fits=m.calls+27*len(log),reuse=m.reuse,short=z["count"]<=97,
             less=z["first"]<9152 and z["repeat"]<6520)
    print("Result",s,flush=True)
    return dict(log=log,wins=wins,selected=p,summary=s,replay=late,issues=m.fallbacks)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("slide266.json",encoded(dict(inputs=src,**run())),write)
