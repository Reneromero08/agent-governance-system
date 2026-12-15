"""Independent cold workers. Seal the full buyer record before grading.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid chronologies, reassembled words, erasures and synthetic interventions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run54.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how to schedule measurements before committing to a law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from concurrent.futures import ThreadPoolExecutor
from random import Random
import sys
import subprocess
import os
from source54 import HERE,require,seal,fetch,pin,sources,WINDOW,HORIZON
from run53 import window,pick,historical,worlds as previous,LONG,NOVEL,FAR,PAIRS,TRI,FIVE
from pairs53 import paired
from meter54 import meter

FIRST = 5481600
N = 64
SHARDS = 8
SEVEN = ("seven_word","seven_error")
RESET = ("stale","stale_error")
SCHOOL = "9f6276aff1466b9d0cf68aa3a3a0c1c8b0da11b951e97a1f9d879bc2ebab6319"
READER = "69398b0b5dab2254741ae7cbc8e3ef17a62dbd108f3b97cc6c119c09a439d8c9"


def files():
    return dict(source=sources(),trial={f:pin(HERE/f) for f in ("meter54.py","buyer54.py",
              "fourteenth54.py","lags54.py","run54.py","grade54.py","protocol.md")})


def worlds(seed):
    yield from previous(seed)
    rng = Random(63635000+seed)
    for m,names in ((7,SEVEN),(3,RESET)):
        p = rng.choice((-1,1))
        base,altered,_ = paired(rng.randint(57,min(112,639//m)),m,p,71360000+seed+m)
        cut = rng.randint(768,1536) if names==RESET else 0
        obsolete = [rng.randrange(2) for _ in range(rng.randint(57,112))]
        for name,c,phase in zip(names,(base,altered),(p,p**m),strict=True):
            def side(t):
                u = t-LONG+WINDOW
                q,r = divmod(u,len(c))
                return obsolete[u%len(obsolete)] if u<cut else int(c[r]*phase**(q%2)>0)
            yield name,[side(t) for t in range(LONG+HORIZON)]


def predict(index,mode):
    from fourteenth54 import load
    *config,tag = load()
    obj,_ = fetch("reader54")
    require(tag==READER and obj["lesson"]==SCHOOL and 0<=index<SHARDS,"inheritance")
    code,rule,*_ = historical()
    compare = meter(config)
    archive = []
    for i in range(index,N,SHARDS):
        seed = FIRST+10*i
        material = window(seed,code,rule,WINDOW)
        bag = {}
        for name,sides in worlds(seed):
            jobs,book = pick(material,sides[LONG-WINDOW:LONG])
            bag[name] = compare(jobs,book,code,rule)
        archive.append([i,bag])
        if len(archive)%4==0:
            print("sealed buyer process",index,"bags prepared",len(archive),flush=True)
    seal("predict54_"+str(index),dict(archive=archive,source=tag,school=SCHOOL,inputs=files()),mode)


def restore():
    archive = {}
    tags = []
    for k in range(SHARDS):
        data,tag = fetch("predict54_"+str(k))
        require(data["source"]==READER and data["school"]==SCHOOL and data["inputs"]==files(),
                "packet drift")
        tags.append(tag)
        for i,bag in data["archive"]:
            require(i%SHARDS==k and i not in archive,"wrong shard")
            archive[i] = bag
    require(set(archive)==set(range(N)),"missing predictions")
    return [archive[i] for i in range(N)],tags


def grade(mode):
    from grade54 import evaluate
    archive,tags = restore()
    seal("results54",dict(sources=tags,**evaluate(archive)),mode)


def call(*args):
    subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:]],check=True)


def batch(mode):
    def run(index):
        call("run54.py","part",str(index),mode)
    with open("/proc/meminfo") as stream:
        free = next(int(s.split()[1]) for s in stream if s.startswith("MemAvailable:"))
    slots = max(1,min(SHARDS,(free//1024**2-4)//2,len(os.sched_getaffinity(0))//2))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(run,range(SHARDS)))


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        call("source54.py","check")
        call("fourteenth54.py","check")
        batch("check")
        call("run54.py","grade","check")
    elif len(sys.argv)==4 and sys.argv[1]=="part":
        predict(int(sys.argv[2]),sys.argv[3])
    elif len(sys.argv)==3 and sys.argv[-1] in ("record","check"):
        {"predict":batch,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run54.py check, or predict|grade record|check")
