"""Cold restarts share the design, never the purchases. Seal all predictions before grading.

FRAME: bridge
CONSTRUCTION INPUTS: paid receipts, earlier clocks and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run52.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn new readings from earlier failures and buy only consequential signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from concurrent.futures import ThreadPoolExecutor
from random import Random
import sys
import subprocess
import os
from lesson52 import HERE,require,seal,fetch,pin,sources,WINDOW,HORIZON
from run50 import window,pick,historical,worlds as previous,LONG,NOVEL
from twins52 import make_pair
from meter52 import compare

FIRST = 5256700
N = 64
SHARDS = 4
FAR = ("longer","widest")
PAIRS = ("double_word","exception")
SCHOOL = "343f366d489361990fa8c27565a7e1f2bce5f9ed21dccfd5168afc9185cb3c14"
READER = "27bc6e2cf933f153b883eb914bf89062d0f6de4ad3691bcafd5d67f68971ae86"


def files():
    return dict(source=sources(),trial={f:pin(HERE/f) for f in ("meter52.py","target52.py",
              "twelfth52.py","twins52.py","run52.py","grade52.py","protocol.md")})


def worlds(seed):
    yield from previous(seed)
    rng = Random(402152000+seed)
    for name,(lo,hi) in zip(FAR,((225,320),(321,448)),strict=True):
        d = rng.randint(lo,hi)
        c = [rng.randrange(2) for _ in range(d)]
        phase = rng.randrange(2)
        yield name,[c[t%d]^(phase*(t//d%2)) for t in range(LONG+HORIZON)]
    a,b,k = make_pair(rng.randint(57,112),32001070+seed)
    for name,c in zip(PAIRS,(a,b),strict=True):
        yield name,[c[(t-LONG+WINDOW)%len(c)] for t in range(LONG+HORIZON)]


def predict(index,mode):
    from twelfth52 import load
    *config,tag = load()
    obj,_ = fetch("reader52")
    require(tag==READER and obj["lesson"]==SCHOOL and 0<=index<SHARDS,"inheritance")
    code,rule,*_ = historical()
    archive = []
    for i in range(index,N,SHARDS):
        seed = FIRST+10*i
        material = window(seed,code,rule,WINDOW)
        bag = {}
        for name,sides in worlds(seed):
            jobs,book = pick(material,sides[LONG-WINDOW:LONG])
            bag[name] = compare(jobs,book,code,rule,config)
        archive.append([i,bag])
        if len(archive)%4==0:
            print("sealed buyer process",index,"bags prepared",len(archive),flush=True)
    seal("predict52_"+str(index),dict(archive=archive,source=tag,school=SCHOOL,inputs=files()),mode)


def restore():
    archive = {}
    tags = []
    for k in range(SHARDS):
        data,tag = fetch("predict52_"+str(k))
        require(data["source"]==READER and data["school"]==SCHOOL and data["inputs"]==files(),
                "packet drift")
        tags.append(tag)
        for i,bag in data["archive"]:
            require(i%SHARDS==k and i not in archive,"wrong shard")
            archive[i] = bag
    require(set(archive)==set(range(N)),"missing predictions")
    return [archive[i] for i in range(N)],tags


def grade(mode):
    from grade52 import evaluate
    archive,tags = restore()
    seal("results52",dict(sources=tags,**evaluate(archive)),mode)


def call(*args):
    subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:]],check=True)


def batch(mode):
    def run(index):
        call("run52.py","part",str(index),mode)
    slots = max(1,min(SHARDS,len(os.sched_getaffinity(0))//2))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(run,range(SHARDS)))


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        call("lesson52.py","check")
        call("twelfth52.py","check")
        batch("check")
        call("run52.py","grade","check")
    elif len(sys.argv)==4 and sys.argv[1]=="part":
        predict(int(sys.argv[2]),sys.argv[3])
    elif len(sys.argv)==3 and sys.argv[-1] in ("record","check"):
        {"predict":batch,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run52.py check, or predict|grade record|check")
