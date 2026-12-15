"""Post hoc. Is a much simpler pre-drift reference sufficient?

FRAME: bridge
CONSTRUCTION INPUTS: public families, ternary response, permitted contacts, anonymous pre-drift phase switches and budgets
VERIFICATION INPUTS: sealed decisions, prior trials, fresh rigs, all shared rotations and single faults, rival instruments and rollback
CARRIER: catalytic_tape
REPRO: python -B run70.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader diagnose an invisible direction and synthesize a different measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with an explicit pre-drift switch bank and a reversible neural register
"""
from collections import Counter

from audit70 import opened
from reader70 import plan,menu
from verify69 import channel
from chambers69 import index
import numpy as np


def run(cases):
    # These are alternative physical devices. Nothing is fed back to
    # the scored experiment. On old wins all comparisons keep the old plan.
    for label,subset in (("archive",cases[:96]),("fresh",cases[96:224])):
        solved = Counter()
        costs = Counter()
        room = Counter()
        for task,row,result in subset:
            if result["old"]["ok"]:
                continue
            _,t,_ = menu(task)
            pairs = row["obs"]["walls"]
            for gain in range(4):
                p = plan(task,extra=(gain*t)%4)
                # Build independently from T and the selected contacts.
                code = [u+[task["t"][index(u,w)]*(gain if mode else 1)%4
                           for mode,*w in p["actions"]] for u in task["x"]]
                receipt = channel(np.array(code,dtype=np.int16),True,True)
                assert receipt["ok"]==p["ok"]
                possible = int(all(((gain-1)*s)%4 for i,j,s in pairs))
                assert not p["ok"] or possible
                room[gain] += possible
                solved[gain] += p["ok"]
                costs[gain] += p["ok"]*len(p["actions"])
        print(label,"possible by pairs",dict(room),"actually solved",dict(solved),
              "total contacts on successes",dict(costs))


if __name__=="__main__":
    run(opened()[2])
