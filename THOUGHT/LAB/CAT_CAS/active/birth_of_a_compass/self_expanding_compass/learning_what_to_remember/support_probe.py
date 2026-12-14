"""Synthesize group probes from the observed boundaries of old readouts.

FRAME: bridge
CONSTRUCTION INPUTS: change/no-change tests on subsets, earlier intervention transcripts
VERIFICATION INPUTS: cold access traces, exact partition checks and new search tasks
CARRIER: catalytic_tape
REPRO: python -B run_support.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use measured dependence to revise the inherited writer and generate smaller searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed response banks and finite deterministic observers with certified group tests
"""
from hashlib import sha256
from evidence import check


def size(op,n):
    # A literal count or a count measured back from the end.
    return max(1,n-(op-128)) if op>=128 else min(n,op+1)


def scan(width,program,test,arm='learned',candidates=None):
    """Return positions witnessed important and all interventions, including misses."""
    order = list(range(width)) if candidates is None else list(candidates)
    check(len(set(order))==len(order) and all(0<=j<width for j in order),'Invalid domain')
    log = []
    def ask(lo,hi):
        group = sum(1<<j for j in order[lo:hi])
        check(group>0,'Empty test')
        reply = bool(test(group))
        log.append([group,int(reply)])
        return reply

    chosen = 0
    if arm=='binary':
        def visit(lo,hi):
            if hi==lo or not ask(lo,hi):
                return 0
            if hi-lo==1:
                return 1<<order[lo]
            mid = (lo+hi)//2
            return visit(lo,mid)|visit(mid,hi)
        return visit(0,len(order)),log

    check(arm in ('singleton','learned','double') and len(program)==3,'Unknown policy')
    i,context,window = 0,0,1
    while i<len(order):
        left = len(order)-i
        step = (1 if arm=='singleton' else min(left,window) if arm=='double'
                else size(program[context],left))
        if not ask(i,i+step):
            i += step
            context,window = 2,step*2
            continue
        # A positive set contains at least one live coordinate. Locate
        # the first one, retaining the untested suffix for the next round.
        end = i+step
        while end-i>1:
            mid = (i+end)//2
            if ask(i,mid):
                end = mid
            else:
                i = mid
        chosen |= 1<<order[i]
        i += 1
        context,window = 1,1
    return chosen,log


def learn(samples):
    # No labels for the best strategy. Replay the factual interventions.
    # Improve one instruction at a time until none reduces the total bill.
    history = []
    def score(program):
        total = 0
        for width,support in samples:
            mask,log = scan(width,program,lambda x:bool(x&support))
            check(mask==support,'Incorrect practice scan')
            total += len(log)
        return total
    limit = max(w for w,_ in samples)
    check(1<=limit<=128,'Invalid calibration width')
    alphabet = [op+j for op in (0,128) for j in range(limit)]
    code = [0,0,0]
    costs = {tuple(code):score(code)}
    history.append([code,costs[tuple(code)]])
    while True:
        children = []
        for i in range(len(code)):
            for op in alphabet:
                candidate = tuple(code[:i]+[op]+code[i+1:])
                if candidate not in costs:
                    costs[candidate] = score(candidate)
                children.append((costs[candidate],candidate))
        price,choice = min(children)
        if price>=history[-1][1]:
            return code,dict(history=history,tried=len(costs))
        code = list(choice)
        history.append([code,price])


def intervene(decoder,stage,row,program,arm):
    # The decoder sees a perturbed raw readout. No lookup of its addresses.
    expected = decoder(stage,row)
    before = sha256(repr(row).encode()).digest()
    def test(bits):
        moves = [(j,value) for j,value in enumerate(row) if bits>>j&1]
        try:
            for j,value in moves:
                row[j] = value+0.5
            try:
                return decoder(stage,row)!=expected
            except ValueError:
                return True
        finally:
            for j,value in reversed(moves):
                row[j] = value
            check(sha256(repr(row).encode()).digest()==before,'Unrestored readout')
    return scan(len(row),program,test,arm)


def indices(mask):
    return [j for j in range(mask.bit_length()) if mask>>j&1]
