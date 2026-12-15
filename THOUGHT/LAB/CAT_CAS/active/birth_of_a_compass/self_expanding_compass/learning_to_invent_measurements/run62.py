"""Freeze the rule, acquire every receipt, then run an independent integer grader.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: unseen fields, full compatible families, withheld phase shifts, absolute receipts and cost controls
CARRIER: catalytic_tape
REPRO: python -B run62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fields, bounded phase changes and explicitly priced collective measurements
"""
from collections import Counter
from hashlib import sha256
from random import Random
from math import comb
import json
import sys
from source62 import require,seal,fetch,hashes
from writer62 import load
from survey62 import certify
from instrument62 import read,sensor

READER = "a707de59baff4067e7030b4b21f32f4f3d605053fd44a15b917453e17ca92443"
# m, k, bits per reading, number of cases
GRID = [(6,3,1,48),(7,4,2,48),(9,6,3,48),(12,8,4,32),(16,12,6,16),(20,16,8,8)]
ARMS = ("learn","classical","replace","retry","once","fixed_replace","reversed","stale")


def files():
    return hashes("run62.py","decode62.py","survey62.py","instrument62.py","protocol.md","verify62.py")


def changes(m,k,b,i):
    seed = 620315000+10000*m+i
    rng = Random(seed)
    size = 0 if i==0 else 1 if i==1 else rng.randrange(k+1) if i%4==2 else k
    sites = rng.sample(range(1,1<<m),size)
    world = {j:rng.randrange(1,1<<b) for j in sites}
    if i==3:
        world = {j:1<<(b-1) for j in sites}
    return world


def acquire(mode):
    code,_,key = load()
    require(key==READER,"reader")
    archive = {}
    for m,k,b,n in GRID:
        bank = {}
        for arm in ARMS:
            mechanism = None if arm in ("classical","fixed_replace") else 0 if arm=="stale" else code
            plan = certify(mechanism,m,k)
            noise = arm in ("replace","fixed_replace","retry","once")
            policy = arm if arm in ("retry","once") else "replace"
            bound = (2 if noise else 1)*m*k+1
            cases = []
            for i in range(n):
                state = changes(m,k,b,i)
                seed = 622904300+10000*m+i
                ask,tape = sensor((1<<m)-1,b,state,seed,noise)
                prediction,counts = read(plan,m,k,b,ask,bound,seed+1134511,policy,arm=="reversed")
                require(len(tape)==counts.get("paid",0)<=bound and
                        sum(row[1] for row in tape)==counts.get("touched",0) and
                        sum(row[2] for row in tape)==counts.get("erased",0),"bill")
                if policy!="retry":
                    require(len(set(row[0] for row in tape))==len(tape),"repeated probe")
                pred = sorted(prediction.items()) if prediction is not None else None
                tag = sha256(json.dumps(tape).encode()).hexdigest()
                cases.append([pred,counts,tag])
            bank[arm] = dict(setup=plan[2] if plan else {},cases=cases)
        archive[str(m)] = bank
        print("acquired",m,n,len(bank),flush=True)
        certify.cache_clear()
    seal("measure62",dict(files=files(),reader=key,archive=archive),mode)


def grade(mode):
    data,tag = fetch("measure62")
    require(data["files"]==files() and data["reader"]==READER,"protocol")
    totals = {}
    fails = []
    for m,k,b,n in GRID:
        bank = data["archive"][str(m)]
        require(set(bank)==set(ARMS),"missing comparison")
        for arm in ARMS:
            cases = bank[arm]["cases"]
            require(len(cases)==n,"dropped")
            total = Counter()
            peak = 0
            for i,(pred,cost,trace) in enumerate(cases):
                actual = changes(m,k,b,i)
                good = pred is not None and dict(pred)==actual and len(pred)==len(actual)
                total.update(n=1,right=int(good),empty=int(pred is None),
                             wrong=int(pred is not None and not good))
                total.update(cost)
                peak = max(peak,cost.get("paid",0))
                if not good:
                    fails.append([m,arm,i,int(pred is None)])
            total["peak"] = peak
            totals[str(m)+"/"+arm] = total
            print(m,arm,*(total[s] for s in ("right","wrong","empty","paid","touched","erased","peak")))
        # A binary restriction to antipodal phases gives a lower bound
        # of one bit per response despite the larger phase alphabet.
        population = sum(comb((1<<m)-1,j) for j in range(k+1))
        total_worlds = sum(comb((1<<m)-1,j)*((1<<b)-1)**j for j in range(k+1))
        totals[str(m)+"/bounds"] = dict(antipodal=population,minimum=(population-1).bit_length(),
              all=total_worlds,individual_cost=(1<<m)-1,mask_rank=bank["learn"]["setup"].get("rank"))
    def exact(m,arm):
        s = totals[str(m)+"/"+arm]
        return s["right"]==s["n"]
    gates = dict(recovery=all(exact(m,"learn") for m,*_ in GRID),
             replace=all(exact(m,"replace") for m,*_ in GRID),
             large=totals["20/learn"]["peak"]<=321 and exact(20,"learn"),
             economy=all(totals[str(m)+"/learn"]["touched"]<=n*((1<<m)-1) for m,k,b,n in GRID),
             fewer=all(totals[str(m)+"/learn"]["paid"]<totals[str(m)+"/classical"]["paid"]
                       and exact(m,"learn") for m,*_ in GRID))
    print("gates",gates)
    seal("results62",dict(receipts=tag,totals=totals,failures=fails,gates=gates),mode)


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        import writer62
        from verify62 import run
        writer62.test("check")
        writer62.teach("check")
        writer62.install("check")
        acquire("check")
        grade("check")
        run("check")
    elif sys.argv[1:] in (["measure","record"],["grade","record"]):
        (acquire if sys.argv[1]=="measure" else grade)("record")
    else:
        raise SystemExit("check or measure|grade record")
