"""A sealed trial of expansion after an observed contradiction.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader and anonymous chronologies of paid signs and blanks
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run50.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent clocks from distances that contradict the inherited hypothesis family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import subprocess
import sys
from random import Random
from blind50 import (HERE,pin,fetch,seal,require,window,historical,pick,WINDOW,LIMIT,LONG)
from fit50 import sources
from run48 import schedules
from meter50 import compare

N = 64
FIRST = 5059000
READER = "7849e7bfa961dfc0bc1409513a5157ec1b9206decfbd8bd701b396e82abdc76d"
SCHOOL = "5c6ab5cf463dfaf8346269ef42df9118d2c41b092e06581764a7da80c840fc3c"
NOVEL = ("beyond","triple_width","fourfold")


def files():
    return dict(source=sources(),trial={f:pin(HERE/f) for f in ("eleventh50.py","grow50.py",
                "meter50.py","protocol.md","run50.py","grade50.py")})


def worlds(seed):
    yield from schedules(seed)
    rng = Random(39000000+seed)
    for k,name in enumerate(NOVEL,1):
        # Omit the exposed recurrence from all three transfer strata.
        d = rng.choice([a for a in range(k*LIMIT+1,(k+1)*LIMIT+1) if a!=61])
        pattern = [rng.randrange(2) for _ in range(d)]
        phase = rng.randrange(2)
        yield name,[pattern[t%d]^(phase*((t//d)%2)) for t in range(LONG+128)]


def predict(mode):
    from eleventh50 import load
    level,feature,learner,_,params,ref = load()
    lesson,tag = fetch("school50")
    require(tag==SCHOOL and ref==READER,"wrong study")
    height,hi,lo,bit = lesson["study"]["message"]
    require(height==level,"threshold drift")
    fixed = (hi*256+lo,2*bit-1)
    print("level",level,"fixed control",fixed,"probe",feature,flush=True)
    code,rule,*_ = historical()
    archive = []
    for i in range(N):
        seed = FIRST+10*i
        material = window(seed,code,rule,WINDOW)
        bag = {}
        for name,sides in worlds(seed):
            jobs,book = pick(material,sides[LONG-WINDOW:LONG])
            bag[name] = compare(jobs,book,code,rule,feature,learner,params,level,fixed)
        archive.append(bag)
        if (i+1)%8==0:
            print("pending",i+1,flush=True)
    seal("predict50",dict(reader=ref,school=tag,archive=archive,inputs=files()),mode)


def grade(mode):
    from grade50 import evaluate
    data,tag = fetch("predict50")
    require(data["reader"]==READER and data["school"]==SCHOOL and data["inputs"]==files(),"drift")
    result = evaluate(data)
    seal("results50",dict(source=tag,**result),mode)


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        for args in (("fit50.py",),("eleventh50.py",),("run50.py","predict"),("run50.py","grade")):
            subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:],"check"],check=True)
    elif len(sys.argv)==3 and sys.argv[2] in ("check","record"):
        {"predict":predict,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run50.py check, or predict|grade record|check")
