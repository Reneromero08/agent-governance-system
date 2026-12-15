"""Keep the old bank design and add two previously unseen error transformations.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid signs, self-imposed erasures and counterfactuals
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run53.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a rival law from a masked explanation and buy a separating measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from concurrent.futures import ThreadPoolExecutor
from random import Random
import sys
import subprocess
import os
from source53 import HERE,require,seal,fetch,pin,sources,WINDOW,HORIZON
from run52 import window,pick,historical,worlds as previous,LONG,NOVEL,FAR,PAIRS
from pairs53 import paired
from meter53 import meter

FIRST = 5359600
N = 64
SHARDS = 4
TRI = ("three_word","three_error")
FIVE = ("five_word","five_error")
SCHOOL = "0f35cd43cde09aa7e6134eb3b9993b57d492ea849fe781921639e393987b4821"
READER = "61de91a215f03b174dffb8ae4c87f46cd73ca808761dd642b75449148feb2124"


def files():
    return dict(source=sources(),trial={f:pin(HERE/f) for f in ("meter53.py","buyer53.py",
              "thirteenth53.py","space53.py","pairs53.py","run53.py","grade53.py","protocol.md")})


def worlds(seed):
    yield from previous(seed)
    rng = Random(83005300+seed)
    for m,names in ((3,TRI),(5,FIVE)):
        p = rng.choice((-1,1))
        original,altered,_ = paired(rng.randint(57,112),m,p,72253000+seed+m)
        for name,c,phase in zip(names,(original,altered),(p,p**m),strict=True):
            def side(t):
                q,r = divmod(t-LONG+WINDOW,len(c))
                return int(c[r]*phase**(q%2)>0)
            yield name,[side(t) for t in range(LONG+HORIZON)]


def predict(index,mode):
    from thirteenth53 import load
    *config,tag = load()
    obj,_ = fetch("reader53")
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
    seal("predict53_"+str(index),dict(archive=archive,source=tag,school=SCHOOL,inputs=files()),mode)


def restore():
    archive = {}
    tags = []
    for k in range(SHARDS):
        data,tag = fetch("predict53_"+str(k))
        require(data["source"]==READER and data["school"]==SCHOOL and data["inputs"]==files(),
                "packet drift")
        tags.append(tag)
        for i,bag in data["archive"]:
            require(i%SHARDS==k and i not in archive,"wrong shard")
            archive[i] = bag
    require(set(archive)==set(range(N)),"missing predictions")
    return [archive[i] for i in range(N)],tags


def grade(mode):
    from grade53 import evaluate
    archive,tags = restore()
    seal("results53",dict(sources=tags,**evaluate(archive)),mode)


def call(*args):
    subprocess.run([sys.executable,"-B",str(HERE/args[0]),*args[1:]],check=True)


def batch(mode):
    def run(index):
        call("run53.py","part",str(index),mode)
    slots = max(1,min(SHARDS,len(os.sched_getaffinity(0))//2))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(run,range(SHARDS)))


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        call("source53.py","check")
        call("thirteenth53.py","check")
        batch("check")
        call("run53.py","grade","check")
    elif len(sys.argv)==4 and sys.argv[1]=="part":
        predict(int(sys.argv[2]),sys.argv[3])
    elif len(sys.argv)==3 and sys.argv[-1] in ("record","check"):
        {"predict":batch,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run53.py check, or predict|grade record|check")
