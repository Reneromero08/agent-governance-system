"""Change the secondary objective only with a prediction of unavoidable failure.

FRAME: bridge
CONSTRUCTION INPUTS: inherited model, self-generated conditional states and terminal cost grammar
VERIFICATION INPUTS: unseen devices, competing controllers and complete enumeration on small families
CARRIER: catalytic_tape
REPRO: python -B run_capacity.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize when a desired guarantee has become impossible
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from evidence import ident,check
from fit_horizon import total,scores
from horizon_logic import development,Forecast,fixed,select
from capacity_grammar import discover,reject,certificate


def choose(reader,m,state,k):
    code = reader[25]
    if reject(code,m,state,k):
        return tuple(code[6:])
    return select(reader[24],m,state,k)


def propose(reader):
    m,roots = development(reader,6)
    check(len(reader)==25 and not reader[24][2],'Unknown parent clock')
    code,study = discover(m,roots)
    print('discovery',code,study['value'],len(study['admitted']),flush=True)
    driver = Forecast(m)
    excluded = []
    for i,(_,state,left) in enumerate(roots):
        for k in range(2,7):
            if reject(code,m,state,k):
                excluded.append((i,k,certificate(code,m,state,k)))
    def trial(rule):
        rows = []
        for i,k,_ in excluded:
            _,state,left = roots[i]
            outcome = driver.plan(rule,state,left,k)
            check(outcome[0]==0,'Proposed certificate fails on a concrete policy')
            rows.append(outcome[1:4])
        return total(rows)
    ranking = [(trial(reader[24]),tuple(reader[24]))]
    for s in scores(reader):
        ranking.append((trial(fixed(s)),fixed(s)))
    gain,replacement = max(ranking,key=lambda pair:pair[0])
    check(gain>ranking[0][0] and replacement[3:8]==replacement[8:],'No beneficial substitution')
    program = list(code+replacement[3:8])
    print('proposal',program,ranking[:3],gain,flush=True)
    return program,dict(model=ident(reader),program=program,grammar=study,rank=ranking,
                        work=driver.work,roots=ident(roots),excluded=excluded)
