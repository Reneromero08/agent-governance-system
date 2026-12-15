"""Sealed acquisition. The old failure panel is diagnostic only.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader, charged comparisons and forced signs on paid histories
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run49.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a measurement for the holes in the inherited sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import subprocess
import sys
from bridge49 import (require,previous,seal,fetch,pin,HERE,PRIMARY,LONG,halves,pick,
                      historical,window,checksum)
from fit49 import sources
from meter49 import calendar,compare,WINDOW,PEER
from run48 import schedules,FIRST as OLD,files as older
from trial45 import parent

N = 64
FIRST = 4973000
READER = "49f7ebd33ad4576f90ecb8d60456753684abd1b312c5a25d2645995bb1f2fd07"


def files():
    return dict(previous=older(),learning=sources(),peer=PEER,trial={f:pin(HERE/f) for f in
                ("tenth49.py","meter49.py","run49.py","grade49.py","protocol.md")})


def diagnostics(code,rule,feature,learner,plan,params):
    prior,ref = previous("predict48")
    grade,score = previous("results48")
    require(ref==grade["source"]=="544fea15ebaf1ccd8df799ebcd8ca71b66ebd2cf526cef584f628b64aae0b04a"
            and score=="f00473a1e9ce5ca2470dcee719f41a7cad9d78d99c5158f48860ab80451522ca"
            and prior["inputs"]==older(),"different historical experiment")
    rows = []
    last = None
    for i,name,r in grade["misses"]:
        if last!=i:
            seed = OLD+10*i
            history = window(seed,code,rule,WINDOW)
            kinds = dict(schedules(seed))
            last = i
        jobs,book = pick(history,kinds[name][LONG-WINDOW:LONG])
        entry = compare(jobs,book,code,rule,feature,learner,plan,params,True)
        require(entry["rows"]["parent"]==prior["archive"][i][name]["rows"]["active"],
                "different historical failure")
        rows.append([i,name,entry])
    require(len(rows)==51,"lost prior failures")
    return rows


def predict(mode):
    from tenth49 import load
    feature,learner,plan,params,ref = load()
    require(ref==READER,"different program")
    print("cold",feature,learner,"calendar",calendar(239)[1],flush=True)
    code,rule,*_ = historical()
    old = diagnostics(code,rule,feature,learner,plan,params)
    print("completed diagnostic panel",len(old),flush=True)
    archive = []
    for i in range(N):
        seed = FIRST+10*i
        material = halves(seed,LONG,code,rule)
        bag = {}
        for name,sides in schedules(seed):
            jobs,book = pick(material,sides[:LONG])
            entry = compare(jobs[-WINDOW:],book[-WINDOW:],code,rule,feature,learner,plan,params)
            if name in PRIMARY:
                table,_,cost,_,_ = parent(book,params[0])
                entry["rows"]["long44"] = [table,LONG,cost,int(bool(table))]
            bag[name] = entry
        archive.append(bag)
        if (i+1)%8==0:
            print("awaiting grade",i+1,flush=True)
    seal("predict49",dict(archive=archive,old=old,reader=ref,inputs=files(),
                          calendar=checksum(calendar(239))),mode)


def grade(mode):
    from grade49 import evaluate
    data,ref = fetch("predict49")
    require(data["inputs"]==files() and data["reader"]==READER and
            data["calendar"]==checksum(calendar(239)),"trial drift")
    result = evaluate(data,schedules,FIRST,N,OLD)
    seal("results49",dict(source=ref,**result),mode)


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        for args in (("fit49.py",),("tenth49.py",),("run49.py","predict"),("run49.py","grade")):
            subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:],"check"],check=True)
    elif len(sys.argv)==3 and sys.argv[2] in ("record","check"):
        {"predict":predict,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run49.py check, or predict|grade record|check")
