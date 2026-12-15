"""Sealed self-starting Compass trials. Only a later process may score answers.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import subprocess
import sys
from random import Random
from transfer48 import (HERE,PARENT,pin,fetch,seal,require,previous,historical,halves,pick,
                        PRIMARY,LONG,window)
from run47 import trials as orders, FIRST as OLD, files as older
from buyer48 import WINDOW
from instrument48 import buyers
from fit48 import sources
from trial45 import parent

N = 64
FIRST = 4847000
READER = "70da94a22094b86391c2b271ccd122471050299ae93483633fadaf3548a6223f"
PRED47 = "056c2748c27fe1f578f2933dbc53a67e6cec432cc24ed4c897189857e6ab1d69"


def files():
    return dict(previous=older(),training=sources(),test={
        n:pin(HERE/n) for n in ("instrument48.py","run48.py","grade48.py","protocol.md","ninth48.py")})


def schedules(seed):
    yield from orders(seed)
    # A counterexample to a known empty-transcript policy. This is calibration.
    yield "trap",[1-t%2 for t in range(LONG+128)]
    # A second switch that may come after the very first question.
    rng = Random(28000000+seed)
    cut = LONG-rng.randint(512,3584)
    x = [rng.randrange(2) for _ in range(rng.randint(23,55))]
    y = [rng.randrange(2) for _ in range(rng.randint(23,55))]
    yield "interrupted",[x[t%len(x)] if t<cut else y[t%len(y)] for t in range(LONG+128)]


def diagnostics(code,rule,learner,plan,params):
    old,ref = previous("predict47")
    require(ref==PRED47 and old["inputs"]==older(),"previous bank")
    results = []
    for i in (37,40,51):
        seed = OLD+10*i
        sides = dict(orders(seed))["change"]
        _,book = pick(window(seed,code,rule,WINDOW),sides[LONG-WINDOW:LONG])
        entry = buyers(book,learner,plan,params,48100+i)
        orig = old["archive"][i]["change"]
        require(entry["rows"]["r47"]==orig["rows"]["active"] and
                entry["notes"]["r47"]["trace"]==orig["notes"]["active"]["trace"],
                "old refusal changed")
        results.append([i,entry])
        print("exposed",i,entry["rows"]["active"][1:],flush=True)
    return results


def predict(mode):
    from ninth48 import load
    learner,plan,params,ref = load()
    require(ref==READER,"wrong program")
    print("cold",ref,learner,flush=True)
    code,rule,*_ = historical()
    old = diagnostics(code,rule,learner,plan,params)
    archive = []
    for i in range(N):
        seed = FIRST+10*i
        material = halves(seed,LONG,code,rule)
        bag = {}
        for name,sides in schedules(seed):
            _,book = pick(material,sides[:LONG])
            entry = buyers(book[-WINDOW:],learner,plan,params,48200+i)
            if name in PRIMARY:
                raw,_,cost,_,_ = parent(book,params[0])
                entry["rows"]["long44"] = [raw,LONG,cost,int(bool(raw))]
            bag[name] = entry
        archive.append(bag)
        if (i+1)%8==0:
            print("sealed awaiting grade",i+1,flush=True)
    seal("predict48",dict(archive=archive,old=old,controller=ref,inputs=files()),mode)


def grade(mode):
    from grade48 import evaluate
    data,sha = fetch("predict48")
    require(data["inputs"]==files() and data["controller"]==READER,"drift")
    report = evaluate(data,schedules,FIRST,N,OLD)
    seal("results48",dict(source=sha,**report),mode)


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        for args in (("fit48.py",),("ninth48.py",),("run48.py","predict"),("run48.py","grade")):
            subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:],"check"],check=True)
    elif len(sys.argv)==3 and sys.argv[2] in ("check","record"):
        {"predict":predict,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run48.py check, or predict|grade record|check")
