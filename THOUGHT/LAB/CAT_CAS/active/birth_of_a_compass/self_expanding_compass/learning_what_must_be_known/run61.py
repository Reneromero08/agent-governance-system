"""Independent cold workers. Seal the full buyer record before grading.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from concurrent.futures import ThreadPoolExecutor
from random import Random
import sys
import subprocess
import os
from source61 import HERE,require,seal,fetch,pin,hashes,WINDOW,HORIZON
from run60 import (window,pick,historical,worlds as previous,LONG,NOVEL,FAR,PAIRS,TRI,
                   FIVE,SEVEN,RESET,DOUBLE,THREE,CROSS,QUAD,LIFT,ORBITS,SMALL,RELAY,ECHO,SPLIT)
from meter61 import meter

FIRST = 6129540
N = 64
SHARDS = 8
SCHOOL = "bdc20d37bd564d3d4eb76dbbfbc800eb2a9bc9b7eab5fe5919282dd111e90225"
READER = "e27af7743f63ae8dff672c03c51f09cd96c29d71eef8899252ec291a44791e75"
BRAID = ("braid","braid_extra")
FIELD = ("empty","field")


def files():
    from writer61 import inputs
    return dict(previous=inputs(),trial=hashes("meter61.py","buyer61.py","run61.py",
                                             "grade61.py","protocol.md","transfer61.py"))


def worlds(seed):
    yield from previous(seed)
    rng = Random(6172170+seed)
    for pair in (BRAID,FIELD):
        d = rng.randint(24,38)
        phase = rng.randrange(2)
        table = [rng.randrange(2) for _ in range(d)]
        clocks = rng.sample(range(9,639//d+1),4)
        if pair==BRAID:
            r = rng.randrange(d)
            dates = [t for t in range(WINDOW,WINDOW+HORIZON) if t%d==r]
            changes = list(zip(clocks[:3],rng.sample(dates,3)))
            counts = [1,2]
        else:
            # No conditioning on whether a change touches the target block.
            changes = [(h,rng.randrange(h*d)) for h in clocks]
            counts = [0,rng.randint(1,4)]
        for name,n in zip(pair,counts,strict=True):
            def bit(t):
                q,j = divmod(t,d)
                return table[j]^((q%2)*phase)^(sum((t-u)%(d*h)==0 for h,u in changes[:n])%2)
            yield name,[bit(t-LONG+WINDOW) for t in range(LONG+HORIZON)]


def predict(index,mode):
    from writer61 import load
    *config,tag = load()
    obj,_ = fetch("reader61")
    require(tag==READER and obj["school"]==SCHOOL and 0<=index<SHARDS,"inheritance")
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
    seal("predict61_"+str(index),dict(archive=archive,source=tag,school=SCHOOL,inputs=files()),mode)


def restore():
    archive = {}
    tags = []
    for k in range(SHARDS):
        data,tag = fetch("predict61_"+str(k))
        require(data["source"]==READER and data["school"]==SCHOOL and data["inputs"]==files(),
                "packet drift")
        tags.append(tag)
        for i,bag in data["archive"]:
            require(i%SHARDS==k and i not in archive,"wrong shard")
            archive[i] = bag
    require(set(archive)==set(range(N)),"missing predictions")
    return [archive[i] for i in range(N)],tags


def grade(mode):
    from grade61 import evaluate
    archive,tags = restore()
    seal("results61",dict(sources=tags,**evaluate(archive)),mode)


def call(*args):
    subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:]],check=True)


def batch(mode):
    def run(index):
        call("run61.py","part",str(index),mode)
    with open("/proc/meminfo") as stream:
        free = next(int(s.split()[1]) for s in stream if s.startswith("MemAvailable:"))
    slots = max(1,min(SHARDS,(free//1024**2-4)//2,len(os.sched_getaffinity(0))//2))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(run,range(SHARDS)))


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        call("writer61.py","check")
        call("transfer61.py","check")
        batch("check")
        call("run61.py","grade","check")
    elif len(sys.argv)==4 and sys.argv[1]=="part":
        predict(int(sys.argv[2]),sys.argv[3])
    elif len(sys.argv)==3 and sys.argv[-1] in ("record","check"):
        {"predict":batch,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run61.py check, or predict|grade record|check")
