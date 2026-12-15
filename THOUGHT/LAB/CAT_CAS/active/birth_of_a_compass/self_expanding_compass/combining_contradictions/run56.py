"""Independent cold workers. Seal the full buyer record before grading.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run56.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how contradictions combine and use them to challenge a confident forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from concurrent.futures import ThreadPoolExecutor
from random import Random
import sys
import subprocess
import os
from source56 import HERE,require,seal,fetch,pin,sources,WINDOW,HORIZON
from run55 import window,pick,historical,worlds as previous,LONG,NOVEL,FAR,PAIRS,TRI,FIVE,SEVEN,RESET,DOUBLE
from pairs53 import paired
from meter56 import meter

FIRST = 5619700
N = 64
SHARDS = 8
THREE = ("cascade_single","cascade_three")
CROSS = ("remote_single","remote_two")
SCHOOL = "3aca50d5e97da0f29d6f4ffcfcc5d03e3308cfe2ac9f1463ba87dd91fc53b772"
READER = "c6ed4325b4bbf0e620b7524412fe3b477662cfaff95a6bbc84e4268dc9bb20ac"


def files():
    return dict(source=sources(),trial={f:pin(HERE/f) for f in ("meter56.py","buyer56.py","union56.py",
              "sixteenth56.py","run56.py","grade56.py","protocol.md")})


def worlds(seed):
    yield from previous(seed)
    rng = Random(56024200+seed)
    for names,m,n in ((THREE,3,3),(CROSS,5,2)):
        d,p = rng.randint(57,112),rng.choice((-1,1))
        w = m*d
        _,single,r = paired(d,m,p,86270000+seed+m)
        changed = list(single)
        audit = {t%w for t in range(WINDOW-33,WINDOW-1)}
        targets = {t%w for t in range(WINDOW,WINDOW+HORIZON)}
        occupied = {r%d}
        for _ in range(1,n):
            extra = rng.choice(sorted(t for t in targets-audit if t%d not in occupied))
            changed[extra] *= -1
            occupied.add(extra%d)
        for name,c in zip(names,(single,changed),strict=True):
            def side(t):
                q,j = divmod(t-LONG+WINDOW,w)
                return int(c[j]*p**(m*q%2)>0)
            yield name,[side(t) for t in range(LONG+HORIZON)]


def predict(index,mode):
    from sixteenth56 import load
    *config,tag = load()
    obj,_ = fetch("reader56")
    require(tag==READER and obj["lesson"]==SCHOOL and 0<=index<SHARDS,"inheritance")
    code,rule,*_ = historical()
    compare = meter(config)
    archive = []
    for i in range(index,N,SHARDS):
        seed = FIRST+10*i
        material = window(seed,code,rule,WINDOW)
        bag = {}
        for name,sides in worlds(seed):
            require(name not in bag,"duplicate schedule")
            jobs,book = pick(material,sides[LONG-WINDOW:LONG])
            bag[name] = compare(jobs,book,code,rule)
        archive.append([i,bag])
        if len(archive)%4==0:
            print("sealed buyer process",index,"bags prepared",len(archive),flush=True)
    seal("predict56_"+str(index),dict(archive=archive,source=tag,school=SCHOOL,inputs=files()),mode)


def restore():
    archive = {}
    tags = []
    for k in range(SHARDS):
        data,tag = fetch("predict56_"+str(k))
        require(data["source"]==READER and data["school"]==SCHOOL and data["inputs"]==files(),
                "packet drift")
        tags.append(tag)
        for i,bag in data["archive"]:
            require(i%SHARDS==k and i not in archive,"wrong shard")
            archive[i] = bag
    require(set(archive)==set(range(N)),"missing predictions")
    return [archive[i] for i in range(N)],tags


def grade(mode):
    from grade56 import evaluate
    archive,tags = restore()
    seal("results56",dict(sources=tags,**evaluate(archive)),mode)


def call(*args):
    subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:]],check=True)


def batch(mode):
    def run(index):
        call("run56.py","part",str(index),mode)
    with open("/proc/meminfo") as stream:
        free = next(int(s.split()[1]) for s in stream if s.startswith("MemAvailable:"))
    slots = max(1,min(SHARDS,(free//1024**2-4)//2,len(os.sched_getaffinity(0))//2))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(run,range(SHARDS)))


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        call("source56.py","check")
        call("sixteenth56.py","check")
        batch("check")
        call("run56.py","grade","check")
    elif len(sys.argv)==4 and sys.argv[1]=="part":
        predict(int(sys.argv[2]),sys.argv[3])
    elif len(sys.argv)==3 and sys.argv[-1] in ("record","check"):
        {"predict":batch,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run56.py check, or predict|grade record|check")
