"""On the two unresolved menus allow more planning and no new measurements.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, anonymous row families, verified branch costs, public probes and previous openings
VERIFICATION INPUTS: new error channels, fixed references, all single faults, novel solutions, matched budgets and rollback
CARRIER: catalytic_tape
REPRO: python -B run68.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse equivalent branches and learn how to leave a solved pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter
import sys
from source68 import require,seal,fetch,hashes
from worlds68 import draw,signature
from play68 import Arena
from search67 import Job,line
from audit66 import exhaustive
from run68 import load,KEY
from bound68 import lower

TEST = "ee375f4f18fd6c0dc00dd0d6b35d0879e9bdb900c943ab7235d49521379c8031"


def resize(job,factor):
    before,tail = job.prefix.split(b"\n",1)
    header = list(map(int,before.split()))
    require(header[8]==job.budget,"budget index")
    header[8] *= factor
    job.budget *= factor
    job.prefix = line(header)+tail


def run(mode):
    trial,tag = fetch("bound68")
    require(tag==TEST,"study")
    engine,p,law,_,code,key,_ = load()
    require(key==KEY,"reader")
    work = Counter()
    rows = []
    for prior in trial["rows"]:
        if prior["solved"]:
            continue
        i = prior["i"]
        W,D,k,a,_ = draw("linked",i)
        require(prior["public"]==signature(W,D,k) and prior["anchor"]==a and
                lower(W,D)==prior["bound"],"menu")
        collisions,tests = exhaustive(W,D)
        work["pair_tests"] += tests
        ledger = []
        solved = False
        # Repeat both recorded orders, with no new inner feedback.
        # The retry retains the memory and order from the original budget.
        for factor in (1,2,4,16,64):
            job = Job(engine,W,D,10)
            resize(job,factor)
            arena = Arena(job,p,law,work)
            for arm in ("first","retry"):
                if arm=="first":
                    item,T = arena.run(a)
                else:
                    item,T = arena.run(a,prior[arm]["proposed"],code[-3:],True)
                if factor==1:
                    require(item["plan"]==prior[arm]["plan"] and not item["work"]["ok"],"retry drift")
                ledger.append(dict(factor=factor,arm=arm,record=item))
                if item["work"]["ok"]:
                    require(not collisions and item["events"]["max_depth"]==11,"verification")
                    solved = True
                    break
            if solved or collisions:
                break
        rows.append(dict(i=i,collisions=collisions,ledger=ledger,solved=solved))
        print(i,"conflicts",len(collisions),"solved",solved,"factor",factor,arm,
              item["work"]["visits"],item["events"].get("events"),flush=True)
    require(len(rows)==2,"cohort")
    seal("extend68",dict(source=hashes("extend68.py"),test=tag,reader=key,work=work,rows=rows),mode)


if __name__=="__main__":
    run(sys.argv[1])
