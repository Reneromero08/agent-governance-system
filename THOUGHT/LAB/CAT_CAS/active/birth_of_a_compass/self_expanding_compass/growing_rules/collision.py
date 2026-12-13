"""Test the frozen learner and enumerate two devices over its full grammar.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change the language of an acquisition policy after exhaustive failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-deck control experiments with a fixed public catalogue
"""
from itertools import product

from growth import ROOT,WORDS,check,cli,ident,priority,save
from one_update import reader
from grow_planner import Builder,adapt,menu
from new_worlds import generate
from verify_growth import rebuild


def complete():
    # The entire admissible grammar, even combinations the proposer
    # never attempted. Duplicate priorities still count as syntax.
    for span in (1,2):
        for n in (1,2):
            for criteria in product(range(len(WORDS)),repeat=n):
                yield span,criteria


def diagnose(write):
    body,policies,patterns = reader()
    group = [menu(w) for k in (2,4) for w in generate(k,30000,12)]
    valid = [menu(w) for k in (2,4) for w in generate(k,40000,16)]
    new,log = adapt(group,[valid],policies[-1],priority(body["weights"]),patterns)
    print("Frozen mixed search",log["start"]["solved"],"of",len(group),
          "witness",log["trigger"] is not None,"result",new,log["admit"],flush=True)
    syntax = list(complete())
    check(len(syntax)==len(set(syntax))==23544,"Policy count")
    # Obtain the shortest observed empty intersection by starting with
    # two individually solvable cases. Always take the first tied failure.
    first = next(i for i,d in enumerate(group[:12]) if Builder(d,patterns).obstruction()["prune"])
    chosen = [first,12]
    solved = []
    for at in chosen:
        d = group[at]
        make = Builder(d,patterns)
        check_tree = rebuild(d.roles,d.questions)
        good = 0
        for i,expr in enumerate(syntax):
            plan = make.build(expr)
            check(plan["tree"]==check_tree(expr),"Independent tree disagreement")
            good |= int(plan["success"])<<i
        check(good>0,"Unsolvable single")
        solved.append(good)
    print("Cases",chosen,"individually",[b.bit_count() for b in solved],"together",
          (solved[0]&solved[1]).bit_count(),flush=True)
    data = dict(parent=ident(body["weights"]),programs=ident(syntax),size=len(syntax),
                attempt=log,selected=new,indices=chosen,states=[vars(group[i]) for i in chosen],
                solutions=[hex(s) for s in solved],both=(solved[0]&solved[1]).bit_count())
    save("collision.json",data,write)


if __name__=="__main__":
    diagnose(*cli(0))
