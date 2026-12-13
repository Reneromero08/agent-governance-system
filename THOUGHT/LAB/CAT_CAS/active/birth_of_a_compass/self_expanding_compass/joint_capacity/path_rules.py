"""Search for a transition rule on counterfactual readings and require a verifiable explanation of every stall.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which lost distinctions to follow when individual omissions fail to diagnose a stalled schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with binary depth counters and independently checked observation budgets
"""
from collections import Counter,deque
from itertools import combinations,permutations,product

NAMES = ("before","drop","add","both")
ATOMS = [(i,"<",j) for i,j in permutations(range(4),2)]
ATOMS += [(i,"=",j) for i,j in combinations(range(4),2)]
DEPTHS = ("once","twice","closure")
MOVES = ("last","path")
PROGRAMS = list(product(DEPTHS,MOVES,ATOMS))


def rank(rows):
    pivots = {}
    for x in rows:
        while x:
            i = x.bit_length()
            if i not in pivots:
                pivots[i] = x
                break
            x ^= pivots[i]
    return len(pivots)


def describe(index):
    depth,mode,(a,op,b) = PROGRAMS[index]
    return dict(propagation=depth,move=mode,comparison=[NAMES[a],op,NAMES[b]])


def insert(values,v):
    return rank([*values,v])>len(values)


def greedy(bank,order=None,free=False):
    plan = []
    for j in (range(len(bank)) if order is None else order):
        for v in bank[j]:
            if insert([a for _,a in plan],v):
                plan.append((j,v))
                if not free:
                    break
    return plan


def reach(bank,selection,program):
    depth,mode,rule = PROGRAMS[program]
    a,op,b = rule
    slots = dict(selection)
    original = list(slots.values())
    n = len(original)
    tests = 0
    parents = {}
    log = []
    # Interpreter. A visit permits one hypothetical edit per
    # candidate. The generated comparison decides what to visit.
    todo = deque([(None,0)])
    while todo:
        source,level = todo.popleft()
        keep = [v for j,v in slots.items() if j!=source]
        for j,options in enumerate(bank):
            if j in parents:
                continue
            for v in options:
                tests += 1
                data = n,len(keep),rank(original+[v]),rank(keep+[v])
                if not (data[a]<data[b] if op=="<" else data[a]==data[b]):
                    continue
                parents[j] = source,v
                log.append([source,j,v,list(data)])
                if j not in slots:
                    attempt = dict(slots)
                    i = j
                    while i is not None:
                        prev,z = parents[i]
                        attempt[i] = z
                        if mode=="last":
                            break
                        i = prev
                    if rank(attempt.values())==n+1:
                        return list(attempt.items()),list(parents),tests,log
                elif depth=="closure" or depth=="twice" and level==0:
                    todo.append((j,level+1))
                break
    return None,list(parents),tests,log


def certify(bank,single,witness):
    # A certificate must match a feasible plan. No labels or
    # teacher schedules are available to a trial.
    k = len(single)
    if len(dict(single))!=k or rank(v for j,v in single)!=k:
        return False
    outside = rank(v for j,row in enumerate(bank) if j not in witness for v in row)
    return outside+len(witness)==k


def extend(bank,single,eligible):
    plan = single[:]
    trials = 0
    for j in sorted(eligible):
        for v in bank[j]:
            trials += 1
            if insert([a for _,a in plan],v):
                plan.append((j,v))
    return plan,trials


def assess(bank,goal,program):
    total = rank(v for row in bank for v in row)
    if total>goal:
        raise ValueError("Inapplicable cost quotient")
    initial = greedy(bank)
    single = initial
    tests = 0
    trace = []
    witness = []
    while len(single)<total:
        more,frontier,trials,log = reach(bank,single,program)
        tests += trials
        trace.append(dict(start=single,proposals=log,result=more))
        if more is None:
            witness = sorted(frontier)
            break
        single = more
    tight = certify(bank,single,witness)
    repaired,work = extend(bank,single,witness) if tight else (single,0)
    counts = Counter(j for j,v in repaired)
    surplus = sum(k-1 for k in counts.values())
    valid = tight and len(repaired)==total and surplus==total-len(single)
    status = []
    if len(single)>len(initial):
        status.append("order")
    if tight and len(single)<total:
        status.append("capacity")
    if total<goal:
        status.append("missing")
    if not valid:
        status.append("unexplained")
    return dict(initial=initial,one=single,slots=surplus,final=repaired,target=goal,
                available=total,valid=valid,classification=status or ["ready"],
                witness=witness,tests=tests+work,trace=trace)


def legacy(bank,goal):
    # Same tie order and same capacity intervention as the clock
    # reader. The live-family implementation is checked separately.
    initial = greedy(bank)
    counts = Counter(j for j,v in initial)
    required = {}
    if len(initial)<goal:
        for m in range(len(bank)):
            lost = goal-rank(v for j,row in enumerate(bank) if j!=m for v in row)
            if lost>1:
                required[m] = lost
    plan = initial[:]
    for j,row in enumerate(bank):
        for v in row:
            if counts[j]>=required.get(j,1):
                break
            if insert([a for _,a in plan],v):
                plan.append((j,v))
                counts[j] += 1
    return dict(one=initial,final=plan,required=sorted(required.items()))


def trial(banks,program):
    records = [assess(bank,goal,program) for bank,goal in banks]
    return records,dict(program=program,tests=sum(r["tests"] for r in records),
                        failed=[i for i,x in enumerate(records) if not x["valid"]])


def synthesize(retained,fresh,previous):
    banks = retained+fresh
    if previous is None:
        old = [legacy(b,d) for b,d in banks]
        failed = [i for i,((b,d),row) in enumerate(zip(banks,old,strict=True))
                  if len(row["final"])<rank(v for col in b for v in col)]
    else:
        old,review = trial(banks,previous)
        failed = review["failed"]
    receipt = dict(old=old,failed=failed,previous=previous,trials=[],survivors=[],
                   chosen=previous,accepted=False)
    if not failed:
        return receipt
    if any(i<len(retained) for i in failed):
        raise ValueError("Already lost an earlier ability")
    for level in DEPTHS:
        winners = []
        for j,(depth,move,condition) in enumerate(PROGRAMS):
            if level!=depth:
                continue
            reports,attempt = trial(banks,j)
            receipt["trials"].append(attempt)
            if not attempt["failed"]:
                winners.append(((MOVES.index(move),attempt["tests"],j),reports))
                receipt["survivors"].append(j)
        if winners:
            (_,_,j),records = min(winners,key=lambda item:item[0])
            receipt.update(chosen=j,rule=describe(j),results=records,accepted=True)
            break
    return receipt
