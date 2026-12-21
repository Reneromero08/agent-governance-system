"""Direct fitting of all full contexts and independent change-of-answer bounds.

FRAME: readout
OFF-FRAME: binary controllers with a common set of context inputs
CARRIER: catalytic_tape
REPRO: python3 -B fork_check.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning failed implications into new experiment choices
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import json


@lru_cache(None)
def contexts(n,k):
    return tuple(sum(1<<i for i in idx) for idx in combinations(range(n),k))


def direct(n,prior,answers):
    # No truth source, conflict clauses or minimal explanations.
    active = {g:{} for g in prior}
    replies = iter(answers)
    table = [-1]*(1<<n)
    trace = []
    fits = 0
    for x in sorted(range(1<<n),key=lambda i:(i.bit_count(),i)):
        one = sum(1<<i for i in range(n) if x>>i&1 and table[x^(1<<i)])
        zero = x^one
        now = [{},{}]
        for g,cells in active.items():
            fits += 1
            neg,pos = cells.get(x&g,(0,0))
            if not pos&one:
                now[0][g] = (neg|(one&~g),pos)
            if not neg&zero:
                now[1][g] = (neg,pos|(zero&~g))
        code = int(bool(now[0]))+2*int(bool(now[1]))
        assert code
        trace.append(code)
        if code==3:
            point,y = next(replies)
            assert point==x
        else:
            y = int(code==2)
        table[x] = y
        active = {g:active[g] for g in now[y]}
        assert active
        for g,state in now[y].items():
            active[g][x&g] = state
    assert next(replies,None) is None
    return table,set(active),bytes(trace).hex(),fits


@lru_cache(None)
def cells(n,g):
    return tuple(tuple(z for z in range(1<<n) if z&g==p)
                 for p in range(1<<n) if p&g==p)


@lru_cache(None)
def block(width,truth):
    # Return all bit flips yielding a unate local table, and the
    # earliest weight at which the full target is ruled out.
    size = 1<<width
    out = (1<<size)-1
    first = width+1
    for j in range(width):
        bit = 1<<j
        low = ((1<<size)-1)//((1<<bit)+1)
        up = low & ~truth & (truth>>bit)
        down = low & truth & ~(truth>>bit)
        if up and down:
            # An admissible flip must touch both directions' edges.
            out = 0
            a,b = up&-up,down&-down
            def weight(bits):
                return min(i.bit_count()+1 for i in range(size) if bits>>i&1)
            first = min(first,max(weight(up),weight(down)))
            if a and b:
                assert not (a|a<<bit)&(b|b<<bit)
        elif down:
            # Only same-color edges can introduce an opposite sign.
            out &= ~((low&truth&(truth>>bit)) | ((low&~truth&~(truth>>bit))<<bit))
        elif up:
            out &= ~((low&~truth&~(truth>>bit)) | ((low&truth&(truth>>bit))<<bit))
    if first<=width:
        # A reversal already present can be repaired by removing one
        # direction. Check the endpoints of a positive and negative edge.
        for j in range(width):
            bit = 1<<j
            low = ((1<<size)-1)//((1<<bit)+1)
            up = low & ~truth & (truth>>bit)
            down = low & truth & ~(truth>>bit)
            if up and down:
                probes = (up&-up)|(down&-down)
                probes |= probes<<bit
                break
        for p in range(size):
            if not probes>>p&1:
                continue
            alt = truth^(1<<p)
            for j in range(width):
                bit = 1<<j
                low = ((1<<size)-1)//((1<<bit)+1)
                if (low & ~alt & (alt>>bit)) and (low & alt & ~(alt>>bit)):
                    break
            else:
                out |= 1<<p
    return out,first


def bounds(n,k,truth):
    result = {}
    for g in contexts(n,k):
        flips = []
        bad = []
        for xs in cells(n,g):
            t = sum(truth[x]<<j for j,x in enumerate(xs))
            possible,fail = block(n-k,t)
            flips.append(sum(1<<x for j,x in enumerate(xs) if possible>>j&1))
            if fail<=n-k:
                bad.append((len(flips)-1,fail+g_weight(xs)))
        if bad:
            must = flips[bad[0][0]] if len(bad)==1 else 0
            result[g] = (False,must,min(cost for _,cost in bad))
        else:
            must = sum(flips)
            peak = max(x.bit_count() for x in range(1<<n) if must>>x&1)
            result[g] = (True,must,peak)
    return result


def g_weight(xs):
    return xs[0].bit_count()


def limit(profiles,available):
    union = peak = 0
    for g in available:
        _,points,price = profiles[g]
        union |= points
        peak = max(peak,price)
    return union.bit_count(),peak


def verify(n,k,run,prior,truth,profiles):
    fitted,after,trace,fits = direct(n,prior,run['asked'])
    assert fitted==truth and trace==run['viable']
    assert after=={g for g in prior if profiles[g][0]}
    front = run['front']
    assert after=={g for g in contexts(n,k) if any((g&f)==f for f in front)}
    for event in run['events']:
        x,y,a = event['setting'],event['other'],event['axis']
        assert x&a and y&a and a.bit_count()==1
        assert truth[x]==truth[y^a]!=truth[x^a]==truth[y]
        assert event['clause']==a|(x^y) and not event['old']&event['clause']
        assert all(g&event['clause'] for g in event['survivors'])
        if event['challenged']:
            assert [x,truth[x]] in run['asked']
    count,width = limit(profiles,prior)
    assert count<=len(run['asked']) and width==run['access']
    return after,fits


def brute(n,k,tables):
    exact = {}
    for t in range(1<<(1<<n)):
        ok = []
        for g in contexts(n,k):
            for xs in cells(n,g):
                signs = [set() for _ in range(n)]
                for x in xs:
                    for i in range(n):
                        if (x|g)>>i&1:
                            continue
                        a,b = t>>x&1,t>>(x|(1<<i))&1
                        if a!=b:
                            signs[i].add(b)
                if any(len(z)==2 for z in signs):
                    break
            else:
                ok.append(g)
        exact[t] = set(ok)
    for t,data in tables.items():
        for g,(valid,flips,peak) in data.items():
            rivals = [u^t for u,h in exact.items() if u!=t and g in h]
            assert valid==(g in exact[t])
            assert flips==sum(1<<x for x in range(1<<n) if g in exact[t^(1<<x)])
            assert peak==max(min(x.bit_count() for x in range(1<<n) if diff>>x&1)
                             for diff in rivals)
    return exact


if __name__=='__main__':
    from audit_fork import lines
    assert __debug__
    rows = json.loads(Path(__file__).with_name('fork_stream.json').read_bytes())
    for name,n,k,line in lines():
        prior = set(contexts(n,k))
        assert len(rows[name])==len(line)
        for row,truth in zip(rows[name],line):
            prior,_ = verify(n,k,row['live'],prior,truth,bounds(n,k,truth))
    print('verified streams',len(rows))
