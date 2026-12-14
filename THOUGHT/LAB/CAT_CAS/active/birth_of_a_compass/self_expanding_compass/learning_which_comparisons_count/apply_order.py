"""Reopen the lineage and submit anonymous jobs to a load-aware group of CPU workers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from rank_orders import ROOT,check
from banks import tasks,build
from last_layer import evaluate
from counting import infer
from embed_order import current,reopen,decode,ident,digest,package,open_record,save,KIND
from evaluate_policy import regression

PIN = "bd1a32352db4688cfec57aef16a188c8b5908f6468fd4699fccedc448b8b74d5"
NAME = "compass.interrupted_pass.v1"
SOURCES = ("banks.py","probe_bank.py","apply_order.py")


def replay(weights):
    language,cursor = current(weights)
    model,conditional,fixed = decode(weights)
    earlier = regression(weights,cursor)
    study = open_record((ROOT/"order.holo").read_bytes(),PIN,KIND)["data"]["study"]
    check(infer()[0]==model,"Lost explanation")
    program = [conditional,fixed]
    result = evaluate(study["problem"],language,cursor,program,9125334)
    for which,key in (("parent","before"),("learned","after")):
        check(result["arms"][which]==study["attempts"][-1][key],"Lost repair")
    return language,cursor,program,dict(earlier=earlier,witness=result,statistic=model)


def jobs(n):
    # One lane per otherwise idle physical core, split between the two
    # cold readers. Execution order cannot change the deterministic cases.
    cpus = os.sched_getaffinity(0)
    physical = {Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list").read_text()
                for i in cpus}
    return max(1,min(n,int((len(physical)-os.getloadavg()[0])/2)))


def main(mode,key):
    cohort = int(key)
    language,cursor,program,kept = replay(reopen(PIN))
    banks = [build(cohort,task)[0] for task in tasks(cohort)]
    work = [(x,7712887+1009*cohort+i) for i,x in enumerate(banks)]
    workers = jobs(len(work))
    print("Reopened",cohort,program,"Workers",workers,flush=True)

    def run(request):
        raw = json.dumps([language,cursor,program,request],separators=(",",":")).encode()
        child = subprocess.run([sys.executable,"-s","-B","probe_bank.py"],input=raw,cwd=ROOT,
                               stdout=subprocess.PIPE,check=True)
        return json.loads(child.stdout)

    size = (len(work)+workers-1)//workers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = [z for group in pool.map(run,[work[i:i+size] for i in range(0,len(work),size)])
                for z in group]
    for (problem,salt),row in zip(work,rows,strict=True):
        row.update(source=ident(problem),salt=salt)
    body = dict(parent=PIN,cohort=cohort,retention=kept,rows=rows,
                sources={f:digest((ROOT/f).read_bytes()) for f in SOURCES})
    raw = package(NAME,body,"hold_all_recipes_and_partial_searches")
    check(open_record(raw,digest(raw),NAME)==body,"Lost records")
    save("answers"+key+".holo",mode,raw)


if __name__=="__main__":
    main(*sys.argv[1:])
