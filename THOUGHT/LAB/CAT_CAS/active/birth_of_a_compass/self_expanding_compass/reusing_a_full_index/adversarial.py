"""Refute corrupted minimum, cost, memory, family and identity claims on the independent audit path.

FRAME: readout
OFF-FRAME: scalar verification of frozen search and storage certificates
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language
"""
from copy import deepcopy
from itertools import combinations,product
import json
from functools import reduce
from operator import xor

from assess import HERE,check,load_cohort,tasks
from ground_truth import add,bounded,judge,translated_rows


def small():
    n = 0
    for m in range(1,7):
        for A in product(range(4),repeat=m):
            truth = {}
            for k in range(1,m+1):
                for z in combinations(A,k):
                    truth.setdefault(reduce(xor,z),k)
                target = reduce(xor,A[:k])
                if target:
                    check(bounded(A,target,list(range(k)))[0]==truth[target],"False bound")
                    n += 1
    return n


def train():
    policy = json.loads((HERE/"policy.holo").read_bytes())["geometry"]["coordinates"]["data"]
    n,D,N,A = policy["problem"]
    words,t = translated_rows(n,D,A,policy["family"]["reference"])
    mask = policy["repair"]["arms"]["learned"]["mask"]
    taps = [j for j in range(len(A)) if (mask>>j)&1]
    cost,work = bounded(words,t,taps)
    check(cost==len(taps) and add(words,mask)==t,"Incorrect development minimum")
    return cost


def corrupt(data):
    cases = tasks(0)
    i,r = next((j,e) for j,e in enumerate(data["rows"]) if
        cases[j][0]=="bounded" and e["trials"]["4096"]["arms"]["learned"]["mask"]
        and len(e["trials"]["4096"]["arms"]["learned"].get("log",[]))==4)
    judge(0,i,cases[i],r)
    names = ("mask","visits","peak","moves","target","source","full","lower","rounds")
    for field in names:
        bad = deepcopy(r)
        arm = bad["trials"]["4096"]["arms"]["learned"]
        if field=="moves":
            bad["moves"][0] = 0
        elif field=="target":
            bad["target"] ^= 1
        elif field=="source":
            bad["source"] = ""
        elif field=="full":
            arm["plan"]["operations"][3][0] -= 1
        elif field=="lower":
            arm["log"][1][0] -= 1
            arm["visits"] -= 1
        elif field=="rounds":
            arm["log"][-1][1] += 1
        else:
            arm[field] = {"mask":0,"visits":65537,"peak":4097}[field]
        try:
            judge(0,i,cases[i],bad)
        except ValueError:
            continue
        raise ValueError("Accepted change of "+field)
    return len(names)


if __name__=="__main__":
    print("Development cost",train(),"Small truth comparisons",small(),
          "Rejected changes",corrupt(load_cohort(0)))
