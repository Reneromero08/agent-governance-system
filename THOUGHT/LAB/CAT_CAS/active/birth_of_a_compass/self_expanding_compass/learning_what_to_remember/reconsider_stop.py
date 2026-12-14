"""Can a branch still be wrong after the inherited decoder announces a unique answer?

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
from itertools import product
from collections import defaultdict
from evidence import check,ident
from bundle_search import decide,class_of


def question(n,plan,table):
    features = [int(i in plan['choices']) for i in range(n)]
    for subset,z,*_ in plan['trace']:
        for i in subset:
            features[i] |= 2<<z
    return {i for i,x in enumerate(features) if table>>x&1}


def simulate(law,true):
    return lambda selected,operation:law[class_of(selected,true)]


def generate(program):
    # Exhaust all nonempty supports on very small virtual devices. Only
    # the inherited overlap rule defines the simulated observations.
    histories = defaultdict(list)
    for n in range(3,8):
        for mask in range(1,1<<n):
            true = tuple(i for i in range(n) if mask>>i&1)
            plan = decide(n,2*n,program,simulate(program[2:5],true))
            histories[n,ident(plan)].append((true,plan))
    faults = []
    proposals = []
    for (n,key),rows in histories.items():
        proposed = tuple(rows[0][1]['choices'])
        actuals = [s for s,p in rows]
        check(proposed in actuals,'Different type of obstruction')
        if len(rows)>1:
            faults.append(dict(n=n,trace=rows[0][1],alternatives=actuals))
        proposals.append((n,rows[0][1],proposed,actuals))
    check(faults,'Nothing to revise')
    return proposals,faults


def synthesize(program):
    proposals,faults = generate(program)
    costs = []
    for table in range(256):
        for signal in range(2):
            wrong = paid = volume = 0
            for n,plan,proposed,truths in proposals:
                selected = question(n,plan,table)
                paid += int(bool(selected))*len(truths)
                volume += len(selected)*len(truths)
                for true in truths:
                    keep = not selected or simulate(program[2:5],true)(selected,None)==signal
                    wrong += int(keep!=(true==proposed))
            costs.append([wrong,paid,volume,table.bit_count(),table,signal])
    score = min(costs)
    check(not score[0] and score[1]>0,'No separating question')
    return score[-2:],dict(counterexamples=faults,groups=len(proposals),optimum=score,
          predictions=ident(costs),viable=sum(v[0]==0 for v in costs),programs=len(costs))


class Exhausted(Exception):
    pass


def search(n,cap,program,edit,ask):
    # All attempts use the same physical budget. The only saved evidence
    # between calls is the ordered trace and the remaining active names.
    table,signal,mode = edit
    accepted = set()
    active = list(range(n))
    replies,trace,passes = {},[],[]
    def query(group,operation):
        addr = tuple(sorted(group))
        check(bool(addr) and operation==program[:2],'Unregistered measurement')
        if addr not in replies:
            if len(trace)==cap:
                raise Exhausted
            replies[addr] = ask(set(addr),operation)
            trace.append([list(addr),replies[addr]])
        return replies[addr]
    def result(closed):
        return dict(trace=trace,passes=passes,answer=sorted(accepted) if closed else None)
    try:
        while active:
            def local(group,op):
                return query({active[i] for i in group},op)
            trial = decide(len(active),2*len(active)+2,program,local)
            if trial['fault'] or len(trial['remaining'])!=1:
                return result(False)
            current = {active[i] for i in trial['choices']}
            target = {active[i] for i in question(len(active),trial,table)}
            item = dict(active=active,choice=sorted(current),probe=sorted(target))
            passes.append(item)
            accepted.update(current)
            if not target:
                return result(True)
            z = query(target,program[:2])
            item['reading'] = z
            if z==signal:
                return result(True)
            if mode==0:
                return result(False)
            if mode==1:
                accepted.update(target)
                return result(True)
            if mode==2:
                for i in sorted(target):
                    if query({i},program[:2])!=signal:
                        accepted.add(i)
                return result(True)
            if len(target)>=len(active) or current&target:
                return result(False)
            active = sorted(target)
    except Exhausted:
        return result(False)
    return result(False)


def select(program,test):
    losses = []
    for mode in range(4):
        wrong = open_cases = readings = width = 0
        for n in (8,9):
            for mask in range(1,1<<n):
                real = [i for i in range(n) if mask>>i&1]
                record = search(n,2*n,program,test+[mode],simulate(program[2:5],real))
                answer = record['answer']
                wrong += int(answer is not None and answer!=real)
                open_cases += int(answer is None)
                readings += len(record['trace'])
                width += sum(len(xs) for xs,_ in record['trace'])
        losses.append([wrong,open_cases,readings,width])
    selected = min(range(4),key=lambda j:losses[j])
    check(losses[selected][:2]==[0,0],'No sound continuation')
    return test+[selected],losses
