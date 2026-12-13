"""Bind the surviving families for each reply and the resulting transfers in separate processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the experiment and the interpretation of a port response from archived evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
import sys

from memory_menu import PICKS,REPLIES,MOVES,check,cli,ident,load,reopen,save,seal,tests
from menu_operations import prepare
from port_reader import OUTCOMES,actions,future,inspect,retained
from search_menu import ARMS,offer_id


def public_states(w,row):
    result,cache = {},{}
    for arm in ARMS:
        p = row["picks"][arm]
        code = offer_id(p)
        if code not in cache:
            z,_ = prepare(w,p)
            cache[code] = inspect(z) if z is not None else None
        result[arm] = [retained(cache[code],p["anchor"],r) for r in OUTCOMES]
    return result


def condition(write,pin):
    questions = load("questions.holo",PICKS,pin)
    reopen(questions["parent"])
    rows = []
    for (level,seed,n,w),row in zip(tests(),questions["rows"],strict=True):
        check((level,seed,n,ident(vars(w)))==(row["level"],row["seed"],row["n"],row["source"]),
              "Source mismatch")
        rows.append(dict(seed=seed,possible=public_states(w,row)))
    save("responses.holo",seal(REPLIES,dict(questions=pin,rows=rows)),write)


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
    check(len({k for row in rows for k in row["targets"]})==640,"Repeated target")
    save("actions.holo",seal(MOVES,dict(responses=pin,rows=rows)),write)


if __name__=="__main__":
    mode = sys.argv.pop(1)
    {"condition":condition,"transfer":transfer}[mode](*cli(1))
