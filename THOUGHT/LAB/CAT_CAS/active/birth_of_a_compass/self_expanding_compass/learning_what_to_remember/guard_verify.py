"""Independent derivation and literal replay of each paid answer and final choice.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_guards.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to validate a conditional deduction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic panels with paid sensor comparisons
"""
from hashlib import sha256
from functools import cache
from collections import deque
from itertools import combinations
from evidence import check,ident


def evaluator(world):
    n = world.n
    truth = [[int(world.audit(i,j)) for j in range(n)] for i in range(n)]
    check(all(truth[i][j]==world.review(i,j) for i in range(n) for j in range(n)),
          'Collision table error')
    sensors = world.columns+world.next
    @cache
    def answer(i,j):
        if i<n and j<n:
            return truth[i][j]
        check(n<=i<3*n and n<=j<3*n,'Unsupported reading')
        x,y = sensors[i-n],sensors[j-n]
        return int(all(x[a]!=x[b] or y[a]==y[b] for a,b in combinations(range(world.size),2)))
    return truth,answer


def closure(n,initial,forward,backward):
    # F(row) says the first role can reconstruct the second. B(column)
    # says the reverse. This replay uses no compiler or learned bytecode.
    pending = deque(initial)
    facts = dict(initial)
    def remember(i,j,bit):
        if (i,j) not in facts:
            pending.append((i,j))
        check(facts.setdefault((i,j),bit)==bit,'Logical conflict')
    while pending:
        i,j = pending.popleft()
        if facts[i,j]:
            if i==j:
                for k in range(n):
                    if forward[i]:
                        remember(i,k,1)
                    if backward[j]:
                        remember(k,j,1)
            if backward[i] and forward[j]:
                remember(j,i,1)
        else:
            if forward[i]:
                remember(i,i,0)
            if backward[j]:
                remember(j,j,0)
            if forward[i] and backward[j]:
                remember(j,i,0)
    return facts


def certify(truth,answer,run,cap,arm):
    n = len(truth)
    state,plan,receipt = run['state'],run['plan'],run['loan']
    calls = run['calls']
    check(len(calls)==state['paid']==receipt['issued']==receipt['disturbed']<=cap and
          receipt['pre']==receipt['post'],'Loan failure')
    raw,flags,log = {},{},sha256()
    for word in calls:
        i,j = divmod(word//2,3*n)
        bit = word%2
        check(min(i,j)>=0 and answer(i,j)==bit,'Bad paid bit')
        log.update(f'{i},{j},{bit}|'.encode('ascii'))
        if i<n:
            raw[i,j] = bit
        else:
            flags[i//n-1,i%n,j//n-1,j%n] = bit
    check(len(raw)+len(flags)==len(calls) and receipt['log']==log.hexdigest() and
          ident([(i,j,x) for (i,j),x in raw.items()])==state['trace'] and
          sorted([*key,v] for key,v in flags.items())==sorted(state.get('sensor',[])),
          'Unaccounted reading')
    known,win,measured = (state[key] for key in ('known','positive','measured'))
    check(len(known)==len(win)==len(measured)==len(plan['codes'])==n and
          all(0<=x<1<<n for x in known+win+measured) and
          all((win[i]|measured[i])&~known[i]==0 for i in range(n)),'Invalid masks')
    facts = {(i,j):win[i]>>j&1 for i in range(n) for j in range(n) if known[i]>>j&1}
    check({(i,j):x for (i,j),x in facts.items() if measured[i]>>j&1}==raw and
          state['derived']==len(facts)-len(raw),'Direct versus inferred')
    if arm in ('learned','both'):
        forward = [flags[0,i,1,i] for i in range(n)]
        backward = [flags[1,i,0,i] for i in range(n)]
        if arm=='both':
            # The conservative procedure can also withhold if the new
            # name in a conclusion has unequal roles. Check containment.
            equal = [a and b for a,b in zip(forward,backward,strict=True)]
            limit = closure(n,raw,equal,equal)
            check(all(limit.get(k)==v for k,v in facts.items()),'Unjustified strict result')
        else:
            check(facts==closure(n,raw,forward,backward),'Different deductive closure')
    errors = [(i,j) for (i,j),z in facts.items() if truth[i][j]!=z]
    check(0<len(plan['ranks'])<=n and all(sorted(rank)==list(range(n))
          for rank in plan['ranks']),'Bad menu response')
    missed = possible = 0
    for i,code in enumerate(plan['codes']):
        check(0<=code<len(plan['ranks']),'Bad message')
        ordered = [truth[i][j] for j in plan['ranks'][code]]
        for a,b in combinations(ordered,2):
            possible += a|b
            missed += (1-a)*b
    return dict(worlds=1,wrong=len(errors),affected=int(bool(errors)),missed=missed,
                possible=possible,unknown=n*n-len(facts),paid=len(calls),sensors=len(flags),
                inferred=len(facts)-len(raw),rejected=state.get('withheld',0),
                perfect=int(not (errors or missed)),messages=len(plan['ranks']))
