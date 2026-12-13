"""Seal all beliefs and port choices without constructing scoring inputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct intermediate questions and preserve alternative continuations on unseen inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from reader_bank import ARMS,check,ident,plan,realize
from bank_memory import MOVES,PICKS,cli,load,panel,reopen,save,seal,tests
from port_reader import OUTCOMES,actions,future,inspect,retained


def seal_actions(write,pin):
    previous = load("questions.holo",PICKS,pin)
    reopen(previous["parent"])
    rows = []
    for (seed,kind,n),row in zip(tests(),previous["rows"],strict=True):
        w = panel(seed,kind,n,0)
        check((seed,ident(vars(w)))==(row["seed"],row["source"]),"Wrong source")
        possible,known = {},{}
        for a in ARMS:
            p = row["picks"][a]
            key = ident(plan(p))
            if key not in known:
                z,_ = realize(w,p)
                check(z is not None or p["kind"]=="defer","Invalid calibration circuit")
                known[key] = inspect(z) if z is not None else None
            possible[a] = [retained(known[key],p["anchor"],r) for r in OUTCOMES]
        tasks = future(seed,n)
        rows.append(dict(seed=seed,possible=possible,targets=[ident(vars(t)) for t in tasks],
                         **actions(tasks,possible)))
    check(len({k for row in rows for k in row["targets"]})==256,"Repeated transfer")
    save("actions.holo",seal(MOVES,dict(questions=pin,rows=rows)),write)


if __name__=="__main__":
    seal_actions(*cli(1))
