"""Seal an answer and unresolved family before opening a later request.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict how changing coordinates alters the cost of a downstream decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software tasks with a supplied change of coordinates and a delayed request
"""
import sys

from decision_memory import FIRST,LATER,cli,ident,load,previous,reopen,save,seal
from decision_tasks import (make_first,outputs,public,request,resume,seeds,signed)
from continuation_device import check,coordinates,start
from plan_replies import plan
from port_reader import actions,future


def ports(seed):
    options = [[[h,start()[1][1]] for h in range(2) if mask>>h&1] for mask in range(4)]
    tasks = future(seed,4)
    return dict(source=seed,targets=[ident(vars(w)) for w in tasks],possible=options,
                **actions(tasks,dict(release=options)))


def first(write,pin):
    _,program = reopen(pin)
    blocks = []
    for r in (4,5):
        tree = plan(r,previous()[1])
        check(tree["missed"]==0,"Incomplete inherited tree")
        print("Built",r,tree["maximum"],tree["total"],tree["compared"],flush=True)
        layouts = []
        for seed in seeds(r):
            spec = coordinates(public(seed,r))
            check(spec["rank"]==r,"Different public rank")
            tests = [make_first(seed,spec,tree,program,k) for k in (1,2,r-1,r,0)]
            layouts.append(dict(seed=seed,spec=spec,tests=tests,ports=ports(seed)))
            print("Bound",seed,len(tests),flush=True)
        blocks.append(dict(rank=r,tree=tree,layouts=layouts))
    save("first.holo",seal(FIRST,dict(ancestor=pin,blocks=blocks)),write)


def later(write,pin):
    saved = load("first.holo",FIRST,pin)
    reopen(saved["ancestor"])
    rows = []
    for block in saved["blocks"]:
        tree = block["tree"]
        for layout in block["layouts"]:
            spec = layout["spec"]
            seed = layout["seed"]
            task = request(seed,spec,-1)
            tags = outputs(spec,task)
            answers = []
            for entry in layout["tests"]:
                later = signed(tags,len(task["rows"]),entry["options"]["active"])
                check(len(set(later))==len(later),"Later request is insufficient")
                answers.append(resume(tree,entry["first"]["leaves"],later))
            rows.append(dict(seed=seed,task=task,answers=answers,ports=ports(seed+3000000)))
    save("later.holo",seal(LATER,dict(first=pin,rows=rows)),write)


if __name__=="__main__":
    stage = sys.argv.pop(1)
    {"first":first,"later":later}[stage](*cli(1))
