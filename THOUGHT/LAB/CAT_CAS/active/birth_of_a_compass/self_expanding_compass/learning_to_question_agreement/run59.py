"""Independent cold workers. Seal the full buyer record before grading.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
from concurrent.futures import ThreadPoolExecutor
from random import Random
import sys
import subprocess
import os
from source59 import HERE,require,seal,fetch,pin,sources,WINDOW,HORIZON
from run58 import (window,pick,historical,worlds as previous,LONG,NOVEL,FAR,PAIRS,TRI,
                   FIVE,SEVEN,RESET,DOUBLE,THREE,CROSS,QUAD,LIFT,ORBITS)
from meter59 import meter

FIRST = 5928940
N = 64
SHARDS = 8
SCHOOL = "9fc3409237560c5dc2c8ce7d2dce948658a3ee0a44598c81ade0cf14d2989815"
READER = "a3f665f9cdb287fc218107ff70d10068886082cf0c611a3b22d4faa975f07f10"
RELAY = ("relay","relay_extra")
SMALL = ("small","small_extra")


def files():
    return dict(source=sources(),trial={f:pin(HERE/f) for f in ("meter59.py","buyer59.py",
              "ask59.py","nineteenth59.py","run59.py","grade59.py","protocol.md","network59.py")})


def worlds(seed):
    yield from previous(seed)
    rng = Random(59127830+seed)
    for pair,g,m in ((RELAY,rng.randint(57,71),9),(SMALL,rng.randint(43,56),11)):
        # A rotating mechanical register. Only a single column of each
        # block sees a second wheel. A second such column in the twin.
        code = [rng.randrange(2) for _ in range(g)]
        polarity = rng.randrange(2)
        w = g*m
        audit = {t%w for t in range(WINDOW-33,WINDOW-1)}
        target = {t%w for t in range(WINDOW,WINDOW+HORIZON)}
        seen = set()
        for name in pair:
            site = rng.choice(sorted(t for t in target-audit if all(t%g!=s%g for s in seen)))
            seen.add(site)
            def bit(t):
                r = t-LONG+WINDOW
                return code[r%g]^((r//g%2)*polarity)^int(r%w in seen)
            yield name,[bit(t) for t in range(LONG+HORIZON)]


def predict(index,mode):
    from nineteenth59 import load
    *config,tag = load()
    obj,_ = fetch("reader59")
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
    seal("predict59_"+str(index),dict(archive=archive,source=tag,school=SCHOOL,inputs=files()),mode)


def restore():
    archive = {}
    tags = []
    for k in range(SHARDS):
        data,tag = fetch("predict59_"+str(k))
        require(data["source"]==READER and data["school"]==SCHOOL and data["inputs"]==files(),
                "packet drift")
        tags.append(tag)
        for i,bag in data["archive"]:
            require(i%SHARDS==k and i not in archive,"wrong shard")
            archive[i] = bag
    require(set(archive)==set(range(N)),"missing predictions")
    return [archive[i] for i in range(N)],tags


def grade(mode):
    from grade59 import evaluate
    archive,tags = restore()
    seal("results59",dict(sources=tags,**evaluate(archive)),mode)


def call(*args):
    subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:]],check=True)


def batch(mode):
    def run(index):
        call("run59.py","part",str(index),mode)
    with open("/proc/meminfo") as stream:
        free = next(int(s.split()[1]) for s in stream if s.startswith("MemAvailable:"))
    slots = max(1,min(SHARDS,(free//1024**2-4)//2,len(os.sched_getaffinity(0))//2))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(run,range(SHARDS)))


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        call("source59.py","check")
        call("nineteenth59.py","check")
        call("network59.py","check")
        batch("check")
        call("run59.py","grade","check")
    elif len(sys.argv)==4 and sys.argv[1]=="part":
        predict(int(sys.argv[2]),sys.argv[3])
    elif len(sys.argv)==3 and sys.argv[-1] in ("record","check"):
        {"predict":batch,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run59.py check, or predict|grade record|check")
