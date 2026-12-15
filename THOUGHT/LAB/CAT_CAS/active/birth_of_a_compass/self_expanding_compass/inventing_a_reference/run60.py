"""Independent cold workers. Seal the full buyer record before grading.

FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
"""
from concurrent.futures import ThreadPoolExecutor
from random import Random
import sys
import subprocess
import os
from source60 import HERE,require,seal,fetch,pin,hashes,WINDOW,HORIZON
from run59 import (window,pick,historical,worlds as previous,LONG,NOVEL,FAR,PAIRS,TRI,
                   FIVE,SEVEN,RESET,DOUBLE,THREE,CROSS,QUAD,LIFT,ORBITS,SMALL,RELAY)
from meter60 import meter

FIRST = 6029140
N = 64
SHARDS = 8
SCHOOL = "78492f64f7100df901249ead9b919071b3b304bcf52f495cce8aeb80f588d37d"
READER = "e32310c2a74c5d25f092ba95230b2ca89abe006557e86ec193e89c84aad1a7e6"
ECHO = ("echo","echo_extra")
SPLIT = ("coupled","independent")


def files():
    from writer60 import inputs
    return dict(previous=inputs(),trial=hashes("meter60.py","buyer60.py","run60.py",
                                             "grade60.py","protocol.md","transfer60.py"))


def worlds(seed):
    yield from previous(seed)
    rng = Random(6092700+seed)
    for pair in (ECHO,SPLIT):
        g = rng.randint(25,40) if pair==ECHO else rng.randint(32,53)
        m = rng.randint(8,639//g-int(pair==SPLIT))
        code = [rng.randrange(2) for _ in range(g)]
        polarity = rng.randrange(2)
        ticks = rng.sample(range(WINDOW,WINDOW+HORIZON),2)
        def bit(t,n):
            r = t-LONG+WINDOW
            y = code[r%g]^((r//g%2)*polarity)^int((r-ticks[0])%(g*m)==0)
            return y^int(n and (r-ticks[1])%(g*(m+int(pair==SPLIT)))==0)
        for i,name in enumerate(pair):
            yield name,[bit(t,i) for t in range(LONG+HORIZON)]


def predict(index,mode):
    from writer60 import load
    *config,tag = load()
    obj,_ = fetch("reader60")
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
    seal("predict60_"+str(index),dict(archive=archive,source=tag,school=SCHOOL,inputs=files()),mode)


def restore():
    archive = {}
    tags = []
    for k in range(SHARDS):
        data,tag = fetch("predict60_"+str(k))
        require(data["source"]==READER and data["school"]==SCHOOL and data["inputs"]==files(),
                "packet drift")
        tags.append(tag)
        for i,bag in data["archive"]:
            require(i%SHARDS==k and i not in archive,"wrong shard")
            archive[i] = bag
    require(set(archive)==set(range(N)),"missing predictions")
    return [archive[i] for i in range(N)],tags


def grade(mode):
    from grade60 import evaluate
    archive,tags = restore()
    seal("results60",dict(sources=tags,**evaluate(archive)),mode)


def call(*args):
    subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:]],check=True)


def batch(mode):
    def run(index):
        call("run60.py","part",str(index),mode)
    with open("/proc/meminfo") as stream:
        free = next(int(s.split()[1]) for s in stream if s.startswith("MemAvailable:"))
    slots = max(1,min(SHARDS,(free//1024**2-4)//2,len(os.sched_getaffinity(0))//2))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(run,range(SHARDS)))


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        call("writer60.py","check")
        call("transfer60.py","check")
        batch("check")
        call("run60.py","grade","check")
    elif len(sys.argv)==4 and sys.argv[1]=="part":
        predict(int(sys.argv[2]),sys.argv[3])
    elif len(sys.argv)==3 and sys.argv[-1] in ("record","check"):
        {"predict":batch,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run60.py check, or predict|grade record|check")
