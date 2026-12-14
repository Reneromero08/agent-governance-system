"""Lock a full run and its cap prefixes before opening the interventions.

FRAME: bridge
CONSTRUCTION INPUTS: previous overlap model and a general subset simulator
VERIFICATION INPUTS: passive calibration tables, untied intervention and independent set bounds
CARRIER: catalytic_tape
REPRO: python -B run_reopen.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find and repair unsupported termination in an inherited search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded membership measurements on passive synthetic switch panels
"""
from sys import argv
from evidence import check,ident,seal,source
from bundle_machine import terminal,wiring
from bundle_search import decide
from reconsider_stop import search
from stop_panels import schedule,build,caps
from stop_cold import fifteen,FIFTEEN

ARMS = ('parent','review','learned','restart','scan','divide')


def manual(n,method,operation,query):
    answer = []
    def split(group):
        if len(group)==1:
            answer.extend(group)
            return
        m = len(group)//2
        left,right = group[:m],group[m:]
        a = query(set(left),operation)
        if a:
            split(left)
        if not a or query(set(right),operation):
            split(right)
    if method=='scan':
        for i in range(n):
            if query({i},operation):
                answer.append(i)
    else:
        split(list(range(n)))
    return answer


def control(n,cap,arm,question,program,edit):
    if arm=='parent':
        prior = decide(n,cap,program,question)
        ok = not prior['fault'] and len(prior['remaining'])==1
        return prior['choices'] if ok else None,[]
    if arm in ('scan','divide'):
        return manual(n,arm,program[:2],question),[]
    method = {'review':0,'learned':edit[-1],'restart':3}[arm]
    run = search(n,cap,program,edit[:2]+[method],question)
    return run['answer'],run['passes']


def play(world,seed,arm,wire,program,edit):
    n = world.n
    budgets = caps(n)
    limit = budgets['wide']
    ask,bill = terminal(world,wire,limit,seed)
    trace,accounts = [],{}
    def purchase(group,op):
        check(op==program[:2],'Unexpected connection')
        z = ask(group,op)
        trace.append([sorted(group),z])
        for label,cap in budgets.items():
            if len(trace)==cap:
                accounts[label] = bill()
        return z
    answer,steps = control(n,limit,arm,purchase,program,edit)
    if len(trace) and arm=='parent':
        check(steps==[],'Changed parent')
    final = bill()
    for label,cap in budgets.items():
        accounts.setdefault(label,final)
        check(accounts[label]['tape']['issued']==min(cap,len(trace)),'Cap mismatch')
    return dict(trace=trace,answer=answer,steps=steps,accounts=accounts)


def main(mode):
    _,code = fifteen()
    wire = wiring(code[:-2])
    runs = []
    for task in schedule():
        world = build(task)
        record = {arm:play(world,task[-1],arm,wire,*code[-2:]) for arm in ARMS}
        runs.append(dict(task=task,stamp=world.stamp,results=record))
        if len(runs)%12==0:
            print('panels',len(runs),flush=True)
    seal('resumed.holo',mode,dict(reader=FIFTEEN,cases=runs,source=source(
         'reopen_session.py','stop_panels.py','bundle_machine.py','bundle_rig.py',
         'reconsider_stop.py','bundle_search.py','STOP_PLAN.md')))


if __name__=='__main__':
    main(argv[1])
