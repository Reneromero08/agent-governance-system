"""Independent stream interpreter, lossless codec and shallow-rewrite audit.

FRAME: readout
OFF-FRAME: residual order of archived byte streams under local composition
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_linotype.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate the next observable by operating on the traces
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous software measurement, no hardware claim
"""
from collections import Counter,defaultdict
from itertools import combinations,islice
from math import factorial,prod

from linotype import reset,update,choose,build,sides


def scan(rows):
    table = Counter()
    for row in rows:
        prev = -1
        for cur in row:
            table[prev,cur] += 1
            prev = cur
        table[prev,-1] += 1
    return table


def apply(rows,rules):
    index = {v:k for k,v in rules.items()}
    # Work backwards, using the disjointness of all selected pairs.
    ans = []
    for row in rows:
        out = []
        i = len(row)
        while i:
            pair = tuple(row[i-2:i]) if i>=2 else None
            if pair in index:
                out.append(index[pair])
                i -= 2
            else:
                out.append(row[i-1])
                i -= 1
        ans.append(out[::-1])
    return ans


def ways(d):
    return factorial(sum(d.values()))//prod(map(factorial,d.values()))


def price(table):
    sizes = [prod(ways(d) for d in groups.values()) for groups in sides(table)]
    costs = [(s-1).bit_length()+1 for s in sizes]
    return min(costs),int(costs[1]<costs[0])


def rank(seq,inventory):
    counts = inventory.copy()
    n = len(seq)
    size = ways(counts)
    code = 0
    for t in seq:
        code += size*sum(v for k,v in counts.items() if k<t)//n
        size = size*counts[t]//n
        assert size
        counts[t] -= 1
        n -= 1
    assert size==1 and not any(counts.values())
    return code


def unrank(code,inventory):
    n = sum(inventory.values())
    size = ways(inventory)
    out = []
    counts = inventory.copy()
    while n:
        for k in sorted(counts):
            width = size*counts[k]//n
            if code>=width:
                code -= width
            else:
                out.append(k)
                size = width
                counts[k] -= 1
                n -= 1
                break
        else:
            raise AssertionError('invalid list rank')
    assert code==0
    return out[::-1]


def decode(table,encoded,history):
    rev = encoded&1
    code = encoded>>1
    groups = sides(table)[1-rev]
    stacks = {}
    for t in sorted(groups,reverse=True):
        code,digit = divmod(code,ways(groups[t]))
        stacks[t] = unrank(digit,groups[t])
    assert not code
    words = {i:[i] for i in range(256)}
    for rules in history:
        for t,(a,b) in rules.items():
            words[t] = words[a]+words[b]
    output = []
    while stacks[-1]:
        seq = []
        t = stacks[-1].pop()
        while t!=-1:
            seq.append(t)
            t = stacks[t].pop()
        if rev:
            seq.reverse()
        output.append([u for t in seq for u in words[t]])
    assert not any(stacks.values())
    return output


def codec(raw,rows,table,history):
    bits,rev = price(table)
    lists = defaultdict(list)
    for row in rows:
        seq = row[::-1] if rev else row
        for a,b in zip([-1]+seq,seq+[-1]):
            lists[a].append(b)
    code = 0
    for k,d in sorted(sides(table)[1-rev].items()):
        code = code*ways(d)+rank(lists[k],d)
    encoded = code*2+rev
    assert encoded.bit_length()<=bits and decode(table,encoded,history)==raw
    return bits


def splices(raw,t):
    size = 2**t-1
    for offset in range(size,64):
        for i,j in combinations(range(64),2):
            a,b = raw[i],raw[j]
            if a[offset-size:offset]!=b[offset-size:offset] or a[offset:]==b[offset:]:
                continue
            yield (offset,i,j),[a,b],[a[:offset]+b[offset:],b[:offset]+a[offset:]]


def candidates(raw,history,t,*,legacy=False):
    fresh = history[t-1]
    eligible = {k for k,v in fresh.items() if t==1 or any(u in history[t-2] for u in v)}
    for key,before,after in islice(splices(raw,t),128):
        for rules in history[:t]:
            assert scan(before)==scan(after)
            source,rival = before,after
            before,after = apply(before,rules),apply(after,rules)
        old,new = scan(before),scan(after)
        delta = new.copy()
        delta.subtract(old)
        diff = {k:n for k,n in delta.items() if n}
        cells = sorted(k for k in diff if eligible.intersection(k))
        if cells:
            cell = cells[0]
            # The grant replaces the final join. Only historical receipt
            # reproduction can apply it to the already joined rows.
            yield dict(key=key,cell=cell,change=diff[cell],diff=diff,
                       before=before if legacy else source,after=after if legacy else rival)


def follow(state,w):
    fit,old,rules,current,start = state
    changed = current.copy()
    changed.update(w['diff'])
    assert min(changed.values())>=0
    changed = +changed
    return build(current,choose(changed,update(fit,old,rules,changed),'live'),start)


def paths(raw,history,states,*,legacy=False):
    levels = [list(candidates(raw,history,t,legacy=legacy)) for t in range(1,5)]
    # Search all consecutive paths. Cache only demanded hypothetical questions.
    def find(i,remaining,alt=None):
        for w in levels[i]:
            if alt is not None:
                if scan(apply(w['before'],alt))!=scan(apply(w['after'],alt)):
                    continue
            head = {k:w[k] for k in ('key','cell','change')}
            head['join'] = i+1
            if remaining==1:
                return [head]
            if 'alt' not in w:
                w['alt'] = follow(states[i],w)
            other = w['alt']
            if other==history[i+1]:
                continue
            tail = find(i+1,remaining-1,other)
            if tail:
                head['alternate_edges'] = len(set(other.values())^set(history[i+1].values()))
                return [head]+tail
        return []
    for depth in range(4,0,-1):
        for i in range(5-depth):
            path = find(i,depth)
            if path:
                return dict(counts=list(map(len,levels)),depth=depth,path=path)
    return dict(counts=list(map(len,levels)),depth=0,path=[])


def verify(raw,mode,run,receipt,*,legacy=False):
    rows = raw
    mirror = [r[::-1] for r in raw]
    history,states = [],[]
    fit = reset()
    start = 256
    table = scan(rows)
    assert receipt(table)==run['tables'][0]
    assert len(run['left'])==4 and len(run['tables'])==5
    for j,left in enumerate(run['left']):
        assert choose(table,fit,mode)==left
        colors = set(left)
        selected = sorted((a,b) for a,b in table if a in colors and b!=-1 and b not in colors)
        rules = dict(enumerate(selected,start))
        history.append(rules)
        start += len(rules)
        rows = apply(rows,rules)
        mirror = apply(mirror,{k:(b,a) for k,(a,b) in rules.items()})
        nxt = scan(rows)
        assert scan(mirror)=={(b,a):n for (a,b),n in nxt.items()}
        assert price(nxt)[0]==price(scan(mirror))[0]
        assert receipt(nxt)==run['tables'][j+1]
        if mode=='live':
            states.append((fit,table,rules,nxt,start))
            fit = update(fit,table,rules,nxt)
        table = nxt
    bits = codec(raw,rows,table,history)
    stats = dict(bits=bits,types=list(map(len,history)),symbols=sum(map(len,rows)),
                 volume=sum(t[1] for t in run['tables']))
    if mode=='live':
        stats.update(paths(raw,history,states,legacy=legacy))
    return stats
