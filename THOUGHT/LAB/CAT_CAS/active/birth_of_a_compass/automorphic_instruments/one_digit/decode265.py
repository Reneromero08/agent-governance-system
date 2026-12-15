"""Verify both compressed instruments and replay the sealed delivery tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh decode265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from codec265 import receive
from grade254 import load,check
from pick264 import pack,read_column,respond
from peel227 import mode,save,encoded,need,digest,lock

SRC = tuple("""
BASIS265.md codec265.py basis265.py basis265.json decode265.py angle264.py
prices264.py sites262.py grade254.py peel227.py pick264.py pick264.json
pick265.py pick265.json off264.json off265.json direct264.json direct265.json
""".split())


def compare(t,idx):
    f,ids,rows,spec = receive(t["time"],t["proof"])
    need(digest(encoded(rows))==t["rows"],"Wire reconstruction")
    upper = spec["verified"]["upper"]
    n = len(ids)
    packet = load(f"off{idx}.json")
    ref = load(f"pick{idx}.json")
    need(packet["schedule"]==digest(encoded(ids)) and ref["sites"]==n,"Identities")
    answers = []
    for col,item in zip(packet["packets"],ref["rows"],strict=True):
        wire = pack(col)
        r = respond(f,read_column(wire,n),ids,upper)
        answers.append(r["ok"] and r["code"]==item["code"])
    cost = [len(t["time"]),len(t["proof"]),63*n,81]
    padded = [8*((b+7)//8) for b in cost]
    stats = dict(sites=n,charge=cost,padded=padded,matches=sum(answers),cases=len(answers),
                 old=ref["first"],price=upper,systems=sum(bool(k) for k in spec["systems"]),
                 first=sum(padded),setup=sum(padded[:2]),repeat=sum(padded[2:]),
                 legacy=sum(ref["padded"][:2]),raw_setup=sum(cost[:2]),
                 raw_next=sum(cost[2:]))
    print("Read back",stats,flush=True)
    return dict(stats=stats,code=digest(encoded(rows)),spec=spec,answers=answers)


def earlier(a,b,head,tick):
    diff = a[tick]-b[tick]
    need(diff>0,"Expected lower per-call cost")
    k = max(1,(b[head]-a[head])//diff+1)
    delta = lambda j: a[head]-b[head]+j*diff
    need(delta(k)>0 and (k==1 or delta(k-1)<=0),"Strict break-even")
    return dict(first=k,saving=delta(k),previous=delta(k-1))


def run():
    p = load("basis265.json")
    check(p["inputs"])
    trials = [compare(t,i) for t,i in zip(p["packets"],(264,265),strict=True)]
    a,b = [t["stats"] for t in trials]
    s = dict(legacy=earlier(a,b,"legacy","repeat"),coded=earlier(a,b,"setup","repeat"),
             raw=earlier(a,b,"raw_setup","raw_next"),
             enough=min(a["systems"],b["systems"])>=5,
             short=max(a["setup"],b["setup"])<4000,
             match=a["matches"]==b["matches"]==3)
    print("Tradeoff",s,flush=True)
    return dict(summary=s,trials=trials)


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in SRC}
    save("decode265.json",encoded(dict(inputs=pins,**run())),write)
