"""Learn how a splice transmits or creates distinctions between services.

FRAME: readout
OFF-FRAME: reconstruction diagnostic on anonymous parser configurations
CARRIER: catalytic_tape
REPRO: python3 -B audit_spindle.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing learning which experiments to compose
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from itertools import combinations, product
from random import Random

from aperture import supported

ALPHABET = "ab0 \t,;'\"\\#-."
N = 16
PAIRS = list(combinations(range(N),2))
CAP = 96
LIMIT = 32
MISSING = 256


def split(column):
    return tuple(int(column[i]!=column[j]) for i,j in PAIRS)


def random_word(rng):
    n = rng.choice((2,3,4,6,8,12,16,24,32))
    return ''.join(rng.choices(ALPHABET,k=n))


def propose(rng,parents,words,seen):
    offers = {}
    for _ in range(128):
        i,j = rng.choices(parents,k=2)
        a,b = words[i],words[j]
        left,right = sorted(rng.sample(range(len(b)+1),2))
        gap = rng.randrange(len(a)+1)
        w = a[:gap]+b[left:right]+a[gap:]
        if len(w)>LIMIT or w in seen or w in offers:
            continue
        kind = str((int(gap==0),int(gap==len(a)),int(right-left==len(b)),
                    min(3,len(w).bit_length()-1)))
        offers[w] = (i,j,left,right,gap,kind)
        if len(offers)==24:
            break
    return offers


def features(edit,masks):
    i,j,_,_,_,kind = edit
    return [kind+str(2*a+b) for a,b in zip(masks[i],masks[j])]


def expected(word,edit,prices,masks,stats):
    # Fixed point keeps the winner invariant to the order of anonymous pairs.
    price = 16+len(word)
    value = 0
    for old,key in zip(prices,features(edit,masks)):
        if old>price:
            yes,total = stats.get(key,(0,0))
            value += (old-price)*((yes+1)*65536//(total+2))
    return value


def learn(mode,incoming,ask,seed,forbid=None):
    stats = {k:list(v) for k,v in incoming.get('stats',{}).items()}
    rng = Random(seed)
    short = (''.join(t) for length in (1,2) for t in product(ALPHABET,repeat=length))
    direct = mode in ('random','early','short')
    start = list(dict.fromkeys(list(ALPHABET)+([] if direct else incoming.get('bank',[]))))
    words,columns,masks,parents,log = [],[],[],[],[]
    seen = set()
    prices = [MISSING]*len(PAIRS)
    work = Counter()
    while len(words)<CAP:
        k = len(words)
        edit = None
        w = None
        if mode=='short':
            w = next(short)
        elif k<len(start):
            w = start[k]
        elif not direct and k>=len(start)+8 and k%5 and parents:
            choices = propose(rng,parents,words,seen)
            work['candidates'] += len(choices)
            if choices:
                if mode=='uniform':
                    w = next(iter(choices))
                else:
                    w = max(choices,key=lambda x:expected(x,choices[x],prices,masks,stats))
                    work['predicted pairs'] += len(choices)*len(PAIRS)
                edit = choices[w]
        if w is None:
            w = random_word(rng)
            while w in seen:
                w = random_word(rng)
        assert w not in seen and 0<len(w)<=LIMIT
        column = tuple(ask(i,w) for i in range(N))
        mask = split(column)
        new = [i for i,bit in enumerate(mask) if bit and prices[i]==MISSING]
        gain = 0
        for i,bit in enumerate(mask):
            if bit and prices[i]>16+len(w):
                gain += prices[i]-16-len(w)
                prices[i] = 16+len(w)
        if edit:
            for key,bit in zip(features(edit,masks),mask):
                row = stats.setdefault(key,[0,0])
                row[0] += bit
                row[1] += 1
        # Single characters are always part of the supplied vocabulary.
        if (len(w)==1 or gain) and mask!=forbid and (mode!='cut' or edit is None):
            parents.append(k)
        depth = 1+max(log[i]['depth'] for i in edit[:2]) if edit else 0
        log.append(dict(word=w,edit=edit,new=new,gain=gain,depth=depth,parent=k in parents))
        seen.add(w)
        columns.append(column)
        masks.append(mask)
        words.append(w)
        if mode=='early' and MISSING not in prices:
            break
    order = sorted((i for i in parents if len(words[i])>1),key=lambda i:-log[i]['gain'])
    state = dict(stats=stats,bank=[words[i] for i in order[:8]])
    return state,log,columns,masks,work


def diagnose(words,columns,ask,work):
    rows = {i:set(range(N)) for i in range(N)}
    trace = []
    cache = {}
    for i in range(N):
        while len(rows[i])>1:
            group = tuple(sorted(rows[i]))
            if group not in cache:
                best = None
                top,bill = 0,1
                for j,col in enumerate(columns):
                    counts = Counter(col[x] for x in group)
                    gain = len(group)**2-sum(v*v for v in counts.values())
                    price = 16+len(words[j])
                    if gain*bill>top*price:
                        best,top,bill = j,gain,price
                cache[group] = best
                work['policy columns'] += len(words)
            j = cache[group]
            if j is None:
                break
            value = ask(i,words[j])
            trace.append((i,j,value))
            rows[i] = {x for x in rows[i] if columns[j][x]==value}
            rows = supported(rows)
            work['matching'] += 1
    assert len(trace)<=240
    return rows,trace
