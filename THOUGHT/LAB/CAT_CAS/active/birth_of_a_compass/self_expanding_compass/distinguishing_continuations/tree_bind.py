"""Rebuild the interpreter cold and seal every branch and follow-up before observing replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use predicted replies to distinguish indistinguishable continuations and anonymous ports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
import sys

from tree_memory import MOVES,PICKS,cli,load,reopen,save,seal
from continuation_device import check,coordinates,ident,public,seeds,start
from plan_replies import allowance,dictionary,fixed,plan
from port_reader import actions,future


def bind(write,pin):
    _,program = reopen(pin)
    check(program is not None,"No learned program")
    full = (1<<len(dictionary()["types"]))-1
    blocks = []
    for r in range(1,5):
        n = 4**r
        limit = allowance(n)
        layouts = [coordinates(public(seed,r)) for seed in seeds(r)]
        check(all(spec["rank"]==r for spec in layouts),"Inconsistent measured rank")
        plans = dict(active=plan(r,program),minimax=plan(r,(full,0)),
                     random=plan(r,(full,0),seed=908010000+r),
                     fixed=fixed(r,limit),fixed_full=fixed(r,(2*n+2)//3))
        blocks.append(dict(rank=r,devices=layouts,plans=plans,limit=limit))
        print("Sealed rank",r,[(a,z["maximum"],z["missed"]) for a,z in plans.items()
                               if "maximum" in z],flush=True)
    save("trees.holo",seal(PICKS,dict(parent=pin,blocks=blocks)),write)


def bind_moves(write,pin):
    data = load("trees.holo",PICKS,pin)
    reopen(data["parent"])
    rows = []
    # Response table takes the set of orientations still possible.
    # An empty or unresolved family cannot authorize a choice.
    possible = [[[h,start()[1][1]] for h in (0,1) if mask>>h&1] for mask in range(4)]
    for block in data["blocks"]:
        r = block["rank"]
        for seed,spec in zip(seeds(r),block["devices"],strict=True):
            check(ident(vars(public(seed,r)))==spec["source"],"Different calibration")
            tasks = future(seed,4)
            out = actions(tasks,dict(release=possible))
            rows.append(dict(seed=seed,source=spec["source"],targets=[ident(vars(t)) for t in tasks],
                             **out))
    check(len({t for row in rows for t in row["targets"]})==32,"Target duplication")
    save("actions.holo",seal(MOVES,dict(trees=pin,rows=rows,possible=possible)),write)


if __name__=="__main__":
    mode = sys.argv.pop(1)
    {"trees":bind,"moves":bind_moves}[mode](*cli(1))
