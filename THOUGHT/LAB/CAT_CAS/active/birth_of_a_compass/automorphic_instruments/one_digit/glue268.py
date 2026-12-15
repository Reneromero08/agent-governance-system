"""Retrospective. What does one shared inventory add to the same local replies?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify268.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether indistinguishable finite waves extend to the odd Picard model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration on the frozen radius-68 family and 76 existing levels
OFF-FRAME: tests compatibility without identifying a physical state
"""
from itertools import product
from math import prod
from grade254 import load
from peel227 import need,mode,save,encoded


def count(options):
    # Count every assignment. This routine never opens the ID key.
    local=prod(len(line) for line in options)
    need(0 < local <= 1_000_000,"Out of enumeration budget")
    whole=[list(xs) for xs in product(*options) if len(set(xs))==len(xs)]
    return local,whole


def run():
    panel=load("binding268.json")
    options=[line[0]["kept"] for line in panel["decisions"]]
    local,whole=count(options)
    need(len(whole)==1,"Unresolved assignment")
    blockers={}
    for i,line in enumerate(options):
        for c in line:
            if c!=whole[0][i]:
                owners=[j for j,x in enumerate(options) if x==[c]]
                need(len(owners)==1,"No unique forced owner")
                blockers.setdefault(owners[0],[]).append(i)
    holes={}
    for owner in blockers:
        sub=options[:owner]+options[owner+1:]
        _,assignments=count(sub)
        holes[owner]=len(assignments)
    # A duplicated singleton makes a locally possible, globally impossible panel.
    u,v=sorted(blockers)[:2]
    bad=[x if j!=v else options[u] for j,x in enumerate(options)]
    need(not count(bad)[1],"Empty is not unique")
    key=panel["keys"]
    bound=[key[c] for c in whole[0]]
    need(bound==list(range(76)),"Grading")
    return dict(local=local,global_count=len(whole),impossible=count(bad)[0],
                duplicated=[u,v],solution=whole[0],correct=len(bound),
                blockers=blockers,without_one_row=holes)


if __name__=="__main__":
    data=run()
    print({k:v for k,v in data.items() if k!="solution"})
    save("glue268.json",encoded(data),mode())
