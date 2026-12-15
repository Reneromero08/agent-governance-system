"""Cold prediction and grading are separate processes with a locked handoff.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run47.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn rival continuations into experiments before committing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
import subprocess
from random import Random
from links47 import (HERE,prior,require,pin,P46,files46,historical,window,schedules,
                     pick,seal,fetch,START,LONG)
from acquire47 import compete
from rivals47 import SIZE,SPAN

FIRST = 4749000
N = 64
WIDTH = SIZE+SPAN+1
READER = "c1f81939a7de0ff48777c5a282fb69c15efb22850f813b04de7570ce4f35024e"


def files():
    return dict(previous=files46(),current={f:pin(HERE/f) for f in
                 ("protocol.md","run47.py","acquire47.py","grade47.py","eighth47.py",
                  "links47.py","rivals47.py")})


def trials(seed):
    yield from schedules(seed)
    # A group of three with one reversal in just one of the three copies.
    # Neither training histories nor buyers have access to the order or width.
    rng = Random(seed+25000000)
    d = rng.randint(10,18)
    stem = [rng.randrange(2) for _ in range(d)]
    inv = rng.randrange(2)
    word = [x^(k%2*inv) for k in range(3) for x in stem]
    word[rng.randrange(3*d)] ^= 1
    offset = rng.randrange(3*d)
    yield "triple",[word[(t+offset)%(3*d)]^(((t+offset)//(3*d))%2*inv) for t in range(LONG+128)]
    # Unrepresentable unless the random word degenerates.
    outside = [rng.randrange(2) for _ in range(61)]
    require(len(set(outside))==2,"constant control")
    yield "outside",[outside[t%61] for t in range(LONG+128)]


def old_case(code,rule,params,plan):
    # Exposed qualitative check only. No old answer determines a parameter.
    packets,old = prior("predictions46")
    require(old==P46 and packets["inputs"]==files46(),"changed parent")
    seed = START+10
    material = window(seed,code,rule,WIDTH)
    name = "alias"
    _,book = pick(material,dict(schedules(seed))[name][LONG-WIDTH:LONG])
    entry = compete(book,params,plan,39)
    orig = packets["archive"][1][name]
    require(entry["rows"]["parent"]==orig["terms"]["learned"] and
            entry["notes"]["parent"]["trace"]==orig["notes"]["learned"]["trace"],
            "old example changed")
    return entry


def predict(mode):
    from eighth47 import load
    plan,params,ref = load()
    require(READER==ref,"reader drift")
    code,rule,*_ = historical()
    diagnostic = old_case(code,rule,params,plan)
    print("cold",plan,ref,flush=True)
    archive = []
    for i in range(N):
        seed = FIRST+10*i
        material = window(seed,code,rule,WIDTH)
        bag = {}
        for name,sides in trials(seed):
            _,book = pick(material,sides[LONG-WIDTH:LONG])
            bag[name] = compete(book,params,plan,47100+i)
        archive.append(bag)
        if (i+1)%8==0:
            print("pending blind grade",i+1,flush=True)
    seal("predict47",dict(archive=archive,diagnostic=diagnostic,controller=ref,inputs=files()),mode)


def grade(mode):
    from grade47 import evaluate
    rec,sha = fetch("predict47")
    require(rec["inputs"]==files() and rec["controller"]==READER,"frozen deployment")
    report = evaluate(rec["archive"],rec["diagnostic"],trials,FIRST,N)
    seal("results47",dict(source=sha,**report),mode)


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        for args in (("fit47.py",),("eighth47.py",),("run47.py","predict"),("run47.py","grade")):
            subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:],"check"],check=True)
    elif len(sys.argv)==3 and sys.argv[2] in ("check","record"):
        {"predict":predict,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("use check, or predict|grade record|check")
