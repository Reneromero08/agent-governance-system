"""Bind complete response functions for both anonymous ports before observing any outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer generative constraints on questions and identify a hidden assignment of planners
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from itertools import product
import sys

from width_memory import (PICKS,REPLIES,MOVES,ARMS,challenges,check,cli,digest,ident,load,
                          reopen,save,seal,start)
from switch_width import prepare
from prior_menus import inspect,release,update
from matched import pair
from bound_value import counts

OUTCOMES = [None]+list(product((0,1),repeat=2))


def retained(ob,stable,reply):
    # Control has only the public offer and the anonymous response.
    # Orientation h means instrument j is connected to port j xor h.
    family = []
    if ob is None:
        reply = None
    for h in (0,1):
        state = start()[1]
        if reply is not None:
            predicted = [reply[h],reply[1-h]]
            if not predicted[stable]:
                continue
            state = update(state,ob,predicted)
        if state[1]:
            family.append([h,state[1]])
    return family


def release_port(ob,family):
    ports = set()
    for h,mask in family:
        choice = release(ob,(0,mask),True)
        if choice<0:
            return -1
        ports.add(h^choice)
    return next(iter(ports)) if len(ports)==1 else -1


def reply_index(reply):
    return 0 if reply is None else 1+2*reply[0]+reply[1]


def public_states(w,row,stable):
    result = {}
    for arm,p in row["picks"].items():
        ob = inspect(prepare(w,p["question"])) if p["question"] is not None else None
        result[arm] = [retained(ob,stable,r) for r in OUTCOMES]
    return result


def condition(write,pin):
    questions = load("questions.holo",PICKS,pin)
    _,(rule,number) = reopen(questions["parent"])
    rows = []
    for (level,seed,n,w),row in zip(challenges(),questions["rows"],strict=True):
        check((level,seed,n,ident(vars(w)))==(row["level"],row["seed"],row["n"],row["source"]),
              "Source mismatch")
        rows.append(dict(seed=seed,possible=public_states(w,row,rule["stable"])))
    save("responses.holo",seal(REPLIES,dict(questions=pin,rows=rows)),write)


def future(seed,n):
    return pair(seed+2000000,n,0,3)


def actions(worlds,possible):
    observations = [inspect(w) for w in worlds]
    choices = {a:[[release_port(ob,belief) for ob in observations] for belief in sets]
               for a,sets in possible.items()}
    majority,direct = [],[]
    prior = start()[1][1]
    for w,ob in zip(worlds,observations,strict=True):
        majority.append(int(2*(ob.extra&prior).bit_count()>prior.bit_count()))
        base,_,joint = counts(w)
        direct.append(int(max(y-z for x,y,z in joint)==base[1]-base[2]))
    return dict(choices=choices,majority=majority,direct=direct)


def transfer(write,pin):
    previous = load("responses.holo",REPLIES,pin)
    questions = load("questions.holo",PICKS,previous["questions"])
    reopen(questions["parent"])
    rows = []
    for j,r in enumerate(previous["rows"]):
        case = questions["rows"][j]
        check(r["seed"]==case["seed"],"Different task")
        tasks = future(r["seed"],case["n"])
        rows.append(dict(seed=r["seed"],targets=[ident(vars(w)) for w in tasks],
                         **actions(tasks,r["possible"])))
    check(len({k for row in rows for k in row["targets"]})==512,"Repeated target")
    save("actions.holo",seal(MOVES,dict(responses=pin,rows=rows)),write)


if __name__=="__main__":
    mode = sys.argv.pop(1)
    {"condition":condition,"transfer":transfer}[mode](*cli(1))
