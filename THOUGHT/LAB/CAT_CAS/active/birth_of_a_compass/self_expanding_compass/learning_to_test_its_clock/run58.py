"""Independent cold workers. Seal the full buyer record before grading.

FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor and opening, synthetic signs and erasures, current paid evidence
VERIFICATION INPUTS: fresh solver schedules, target signs and competing buyers
CARRIER: catalytic_tape
REPRO: python -B run58.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an experiment to question the coordinate system itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded signed returns on finite balanced rows
"""
from concurrent.futures import ThreadPoolExecutor
from random import Random
from math import gcd
from functools import lru_cache
import sys
import subprocess
import os
from source58 import HERE,require,seal,fetch,pin,sources,WINDOW,HORIZON
from run57 import window,pick,historical,worlds as previous,LONG,NOVEL,FAR,PAIRS,TRI,FIVE,SEVEN,RESET,DOUBLE,THREE,CROSS,QUAD,LIFT
from pairs53 import paired
from meter58 import meter

FIRST = 5819520
N = 64
SHARDS = 8
ORBITS = ("digits_small","digits_middle","digits_edge","digits_over")
BANDS = ((57,223),(224,447),(448,639),(640,1024))
SCHOOL = "671f8c056186c379b62291166d15491da055140d052a3945b354139b3dd5c6de"
READER = "abb09bbfff1ab9541d1e87af0f9a3ad70ebe0db256512f1b90c2a95574dd3595"


def files():
    return dict(source=sources(),trial={f:pin(HERE/f) for f in ("meter58.py","buyer58.py",
              "eighteenth58.py","run58.py","grade58.py","protocol.md")})


@lru_cache(None)
def periods():
    out = [[] for _ in BANDS]
    for m in range(3,2200,2):
        r = 1
        for h in range(1,1025):
            r = 2*r%m
            if r in (1,m-1):
                for k,(lo,hi) in enumerate(BANDS):
                    if lo<=h<=hi:
                        out[k].append((m,h,1 if r==1 else -1))
                break
    return out


def fractions(seed):
    rng = Random(58510300+seed)
    for name,choices in zip(ORBITS,periods(),strict=True):
        m,h,p = rng.choice(choices)
        z = rng.randrange(1,m)
        while gcd(z,m)!=1:
            z = rng.randrange(1,m)
        yield name,z,m,h,p


def worlds(seed):
    yield from previous(seed)
    for name,z,m,h,p in fractions(seed):
        values = []
        for _ in range(LONG+HORIZON):
            y,z = divmod(2*z,m)
            values.append(y)
        yield name,values


def predict(index,mode):
    from eighteenth58 import load
    *config,tag = load()
    obj,_ = fetch("reader58")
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
    seal("predict58_"+str(index),dict(archive=archive,source=tag,school=SCHOOL,inputs=files()),mode)


def restore():
    archive = {}
    tags = []
    for k in range(SHARDS):
        data,tag = fetch("predict58_"+str(k))
        require(data["source"]==READER and data["school"]==SCHOOL and data["inputs"]==files(),
                "packet drift")
        tags.append(tag)
        for i,bag in data["archive"]:
            require(i%SHARDS==k and i not in archive,"wrong shard")
            archive[i] = bag
    require(set(archive)==set(range(N)),"missing predictions")
    return [archive[i] for i in range(N)],tags


def grade(mode):
    from grade58 import evaluate
    archive,tags = restore()
    seal("results58",dict(sources=tags,**evaluate(archive)),mode)


def call(*args):
    subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:]],check=True)


def batch(mode):
    def run(index):
        call("run58.py","part",str(index),mode)
    with open("/proc/meminfo") as stream:
        free = next(int(s.split()[1]) for s in stream if s.startswith("MemAvailable:"))
    slots = max(1,min(SHARDS,(free//1024**2-4)//2,len(os.sched_getaffinity(0))//2))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(run,range(SHARDS)))


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        call("source58.py","check")
        call("eighteenth58.py","check")
        batch("check")
        call("run58.py","grade","check")
    elif len(sys.argv)==4 and sys.argv[1]=="part":
        predict(int(sys.argv[2]),sys.argv[3])
    elif len(sys.argv)==3 and sys.argv[-1] in ("record","check"):
        {"predict":batch,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run58.py check, or predict|grade record|check")
