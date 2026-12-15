"""Compare two cross-directions and full polygon prices at each selected deletion.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cross266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from angle264 import geometry,verify,TARGET,UNIT,bounds
from joint266 import grade,read,higher,kernel
from wire266 import packet,put
from swap265 import Search
from slide266 import SRC as BASE
from grade254 import load,check
from peel227 import need,mode,digest,encoded,save,lock

SRC = BASE+("CROSS266.md","cross266.py","slide266.json")
ANGLES = (3,5,64,192)
NORMALS = (32,128,224)+ANGLES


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
    old = load("slide266.json")
    check(old["inputs"])
    m = Search()
    H = kernel(m.m.f)
    cache = {}
    def test(h,j):
        if tuple(h) not in cache:
            p = packet(m.m,h,ANGLES)
            cache[tuple(h)] = dict(packet=p,removed=j,check=grade(m.m,H,p["time"],p["proof"]))
        return cache[tuple(h)]
    ids = read(m.m,old["selected"]["time"],old["selected"]["proof"])[0]
    retained = [old["wins"][0]]
    controls = []
    for t in old["log"][0]["finalists"]:
        j = t["removed"]
        controls.append(test([k for k in ids if j!=k],j))
    log = []
    failures = 0
    while failures<2 and len(ids)>86:
        sets = {j:[i for i in ids if i!=j] for j in ids}
        prices = sorted((m.project(v,3)[0],j) for j,v in sets.items())
        bids = []
        for price,j in prices:
            if price>prices[9][0]:
                break
            strips = {k:m.project(sets[j],k)[0] for k in NORMALS}
            cost = bounds(geometry(strips)[0],UNIT)[1]
            bids.append((cost,j,strips))
        bids.sort()
        finalists = [test(sets[j],j) for v,j,s in bids[:2]]
        best = min(range(len(finalists)),key=lambda i:(
                 finalists[i]["check"]["summary"]["joint"],finalists[i]["removed"]))
        winner = finalists[best]
        ids = sets[winner["removed"]]
        if winner["check"]["summary"]["deliver"]:
            retained.append(trim(m.m,winner))
            failures = 0
        else:
            failures += 1
        print("Step",len(ids),best,winner["removed"],failures,flush=True)
        log.append(dict(prices=prices,bids=bids,finalists=finalists,winner=best))
    def key(i):
        s = retained[i]["choice"]
        return s["sites"],s["first"],s["upper"]
    index = min(range(len(retained)),key=key)
    cheap = min(range(len(retained)),key=lambda i:key(i)[1])
    p = retained[index]["packet"]
    late = grade(m.m,H,p["time"],p["proof"])
    z = late["summary"]
    need(z["first"]==retained[index]["choice"]["first"] and z["deliver"] and
         z["joint"]==retained[index]["choice"]["upper"],"Unsent dependency")
    s = dict(winner=index,least_bits=cheap,count=z["count"],upper=z["joint"],
             first=z["first"],repeat=z["repeat"],fits=m.calls+9*len(cache),
             reuse=m.reuse,short=z["count"]<=97,cases=len(cache),
             passes=sum(t["check"]["summary"]["deliver"] for t in controls),
             angles=read(m.m,p["time"],p["proof"])[1])
    print("Cross",s,flush=True)
    return dict(log=log,wins=retained,controls=controls,selected=p,summary=s,
                replay=late,issues=m.fallbacks)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("cross266.json",encoded(dict(inputs=src,**run())),write)
