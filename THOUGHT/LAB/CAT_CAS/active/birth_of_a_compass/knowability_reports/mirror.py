"""Forecast responses without choosing a single correspondence.

FRAME: readout
OFF-FRAME: reconstruction diagnostic on anonymous string services
CARRIER: catalytic_tape
REPRO: python3 -B audit_mirror.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, forecasting distinctions under inferred correspondences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter, defaultdict
from random import Random

ABC = 'ab0 ,;'
LIMIT = 16
CAP = 24


def align(a,b):
    f = dict(zip(a,b))
    if len(a)!=len(b) or len(set(f.values()))!=len(f) or any(f[x]!=y for x,y in zip(a,b)):
        return None
    for x in set(f)-set(f.values()):
        y = x
        while y in f:
            y = f[y]
        f[y] = x
    return ''.join(f.get(c,c) for c in ABC)


def act(g,w):
    return w.translate(str.maketrans(ABC,g))


def pairs(n):
    return n*(n-1)//2


def bounds(groups,colors):
    """Intervals within a single paired cell, independent of ordering."""
    n = sum(groups)
    assert n==sum(colors)
    tied = sum(map(pairs,groups))
    equal = sum(map(pairs,colors))
    total = pairs(n)
    # A group of size k can take at most the k most concentrated items.
    # It must have at least the collisions of a balanced allocation.
    lo,hi = max(0,tied-equal),min(tied,total-equal)
    for bins,stock in ((groups,colors),(colors,groups)):
        maximum = minimum = 0
        available = sorted(stock,reverse=True)
        for k in bins:
            q,r = divmod(k,len(stock))
            minimum += len(stock)*pairs(q)+q*r
            left = k
            for c in available:
                maximum += pairs(min(left,c))
                left -= min(left,c)
                if not left:
                    break
        lo = max(lo,tied-maximum)
        hi = min(hi,tied-minimum)
    assert 0<=lo<=hi
    return lo,hi,(tied*(total-equal)*100000//total if total else 0)


def groups(cols,n):
    out = defaultdict(list)
    for i in range(n):
        out[tuple(col[i] for col in cols)].append(i)
    return out


def correspondence(g,bank,n):
    overlap = [(w,act(g,w)) for w in bank if act(g,w) in bank]
    left = groups([bank[w] for w,_ in overlap],n)
    right = groups([bank[v] for _,v in overlap],n)
    if {k:len(v) for k,v in left.items()}!={k:len(v) for k,v in right.items()}:
        return None
    return [(left[k],right[k]) for k in left]


def forecast(cells,source,classes):
    low = high = expectation = 0
    hist = []
    for left,right in cells:
        c = Counter(source[i] for i in left)
        sizes = list(Counter(classes[i] for i in right).values())
        a,b,e = bounds(sizes,list(c.values()))
        low += a
        high += b
        expectation += e
        hist.append((right,sorted(c.items())))
    return dict(low=low,high=high,mean=expectation,hist=hist)


def coverage():
    # Euler tour of the complete directed graph, including loops.
    links = {a:list(ABC) for a in ABC}
    stack,out = [ABC[0]],[]
    while stack:
        x = stack[-1]
        if links[x]:
            stack.append(links[x].pop())
        else:
            out.append(stack.pop())
    text = ''.join(out[::-1])
    assert len(set(zip(text,text[1:])))==len(ABC)**2
    return [text[i:i+LIMIT] for i in range(0,len(text)-1,LIMIT-1)]


def partition(col):
    ids = {}
    return tuple(ids.setdefault(x,len(ids)) for x in col)


def learn(ask,n,prior,seed,mode,ban=None):
    rng = Random(seed)
    bank,log,index = {},[],{}
    maps = dict.fromkeys(prior.get('maps',[]))
    seeds = list(dict.fromkeys(list(ABC)+prior.get('words',[])))
    if mode in ('random','tour'):
        seeds = coverage() if mode=='tour' else []
        maps = {}
    work = Counter()
    blocked = set()
    classes = [()] * n
    unresolved = pairs(n)
    wins = Counter()
    for step in range(CAP):
        if not unresolved:
            break
        word = parent = op = pred = None
        if step<len(seeds):
            word = seeds[step]
        elif mode not in ('random','tour'):
            best = (0,0,0)
            for g in maps:
                if g in blocked:
                    continue
                cells = correspondence(g,bank,n)
                work['fits'] += 1
                if cells is None:
                    blocked.add(g)
                    continue
                for j,(source,col) in enumerate(bank.items()):
                    if not log[j]['gain'] or partition(col)==ban:
                        continue
                    if mode=='roots' and log[j]['parent'] is not None:
                        continue
                    target = act(g,source)
                    if target in bank:
                        continue
                    work['forecasts'] += 1
                    guess = forecast(cells,col,classes)
                    score = (guess['low'],guess['mean'],-len(target))
                    if score>best:
                        word,parent,op,pred,best = target,j,g,guess,score
        if word is None:
            word = ''.join(rng.choices(ABC,k=LIMIT))
            while word in bank:
                word = ''.join(rng.choices(ABC,k=LIMIT))
        assert word not in bank and 0<len(word)<=LIMIT
        # Complete prediction goes to the scorer before it gives any replies.
        record = dict(word=word,parent=parent,op=op,pred=pred)
        col = ask(record)
        classes = [a+(v,) for a,v in zip(classes,col)]
        remaining = sum(pairs(k) for k in Counter(classes).values())
        gain = unresolved-remaining
        if pred:
            ok = all(sorted(Counter(col[i] for i in group).items())==hist
                     for group,hist in pred['hist'])
            if ok and gain:
                wins[op] += gain
            if not ok:
                blocked.add(op)
            record['matched'] = ok
        if mode not in ('random','tour'):
            key = len(word),tuple(sorted(col))
            for earlier in index.get(key,[]):
                if partition(col)==ban or partition(bank[earlier])==ban:
                    continue
                for a,b in [(earlier,word),(word,earlier)]:
                    g = align(a,b)
                    if g and g!=ABC:
                        maps.setdefault(g,None)
            index.setdefault(key,[]).append(word)
        bank[word] = col
        log.append(dict(**record,gain=gain,reply=col))
        unresolved = remaining
    valid = [g for g in wins if g not in blocked and correspondence(g,bank,n) is not None]
    words = [x['word'] for x in sorted(log,key=lambda r:-r['gain'])
             if len(x['word'])>1 and x['gain']]
    state = dict(words=words[:8],maps=sorted(valid,key=lambda g:-wins[g])[:8])
    return state,log,dict(work,blocked=len(blocked),proposed=len(maps))
