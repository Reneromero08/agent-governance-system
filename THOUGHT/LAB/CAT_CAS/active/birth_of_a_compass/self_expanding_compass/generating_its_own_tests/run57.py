"""Independent cold workers. Seal the full buyer record before grading.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run57.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate independent tests of inherited limits and invent a new neural readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from concurrent.futures import ThreadPoolExecutor
from random import Random
import sys
import subprocess
import os
from source57 import HERE,require,seal,fetch,pin,sources,WINDOW,HORIZON
from run56 import window,pick,historical,worlds as previous,LONG,NOVEL,FAR,PAIRS,TRI,FIVE,SEVEN,RESET,DOUBLE,THREE,CROSS
from pairs53 import paired
from meter57 import meter

FIRST = 5718300
N = 64
SHARDS = 8
QUAD = ("quartet_single","quartet_four")
LIFT = ("lift_three","lift_six")
SCHOOL = "06ed58bd5757ccca23bc70b1afb78d6d1392f9704fe18c1647f17b0c20d38bad"
READER = "c6d286db92568d38241234d4228d6a3d40d31d39ea5b485dcb50818573ff34df"


def files():
    return dict(source=sources(),trial={f:pin(HERE/f) for f in ("meter57.py","buyer57.py",
              "seventeenth57.py","run57.py","grade57.py","protocol.md")})


def worlds(seed):
    yield from previous(seed)
    rng = Random(57820400+seed)
    for names,m in ((QUAD,4),(LIFT,3)):
        d,p = rng.randint(57,106),rng.choice((-1,1))
        _,single,r = paired(d,m,p,86430000+seed+m)
        if names==LIFT:
            # The longer member is a lift of the first, then a single
            # deviation on the second clock in a different residue.
            changed = list(single)+[x*p for x in single]
            count = 1
        else:
            changed = list(single)
            count = 3
        w = len(changed)
        audit = {t%w for t in range(WINDOW-33,WINDOW-1)}
        targets = {t%w for t in range(WINDOW,WINDOW+HORIZON)}
        occupied = {r%d}
        for _ in range(count):
            extra = rng.choice(sorted(t for t in targets-audit if t%d not in occupied))
            changed[extra] *= -1
            occupied.add(extra%d)
        for name,c in zip(names,(single,changed),strict=True):
            def side(t):
                q,j = divmod(t-LONG+WINDOW,len(c))
                return int(c[j]*p**((len(c)//d)*q%2)>0)
            yield name,[side(t) for t in range(LONG+HORIZON)]


def predict(index,mode):
    from seventeenth57 import load
    *config,tag = load()
    obj,_ = fetch("reader57")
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
    seal("predict57_"+str(index),dict(archive=archive,source=tag,school=SCHOOL,inputs=files()),mode)


def restore():
    archive = {}
    tags = []
    for k in range(SHARDS):
        data,tag = fetch("predict57_"+str(k))
        require(data["source"]==READER and data["school"]==SCHOOL and data["inputs"]==files(),
                "packet drift")
        tags.append(tag)
        for i,bag in data["archive"]:
            require(i%SHARDS==k and i not in archive,"wrong shard")
            archive[i] = bag
    require(set(archive)==set(range(N)),"missing predictions")
    return [archive[i] for i in range(N)],tags


def grade(mode):
    from grade57 import evaluate
    archive,tags = restore()
    seal("results57",dict(sources=tags,**evaluate(archive)),mode)


def call(*args):
    subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:]],check=True)


def batch(mode):
    def run(index):
        call("run57.py","part",str(index),mode)
    with open("/proc/meminfo") as stream:
        free = next(int(s.split()[1]) for s in stream if s.startswith("MemAvailable:"))
    slots = max(1,min(SHARDS,(free//1024**2-4)//2,len(os.sched_getaffinity(0))//2))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(run,range(SHARDS)))


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        call("source57.py","check")
        call("seventeenth57.py","check")
        batch("check")
        call("run57.py","grade","check")
    elif len(sys.argv)==4 and sys.argv[1]=="part":
        predict(int(sys.argv[2]),sys.argv[3])
    elif len(sys.argv)==3 and sys.argv[-1] in ("record","check"):
        {"predict":batch,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run57.py check, or predict|grade record|check")
