"""Infer transfers from anonymous histograms and design locally executable masks.

FRAME: readout
OFF-FRAME: anonymous route learning from disposable rehearsals
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_jacquard.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, compile predictable experiments across unidentified recurring routes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated distributed reads
"""
from collections import Counter,defaultdict
from math import comb,lcm
from random import Random

MODES = ('live','random','linear','balanced','pilots','affine')


def measurements(hist,commands,t,u):
    # Align bit positions in each three-bit period. Current command is pending.
    sent = {}
    for h,z in hist:
        if h not in sent:
            sent[h] = sum(int((h>>(t-j//3)) in m)<<j for j,m in enumerate(commands))
    received = {}
    for h,z in hist:
        value = sum(((h>>(t-1-r))&1)<<(3*r+2) for r in range(t))
        value |= sum(((z>>(2*t+u-1-j))&1)<<(3*(j//2)+j%2) for j in range(2*t+u))
        received[h,z] = value
    return sent,received


def group(hist,sent,received,mask):
    src,dst = defaultdict(Counter),defaultdict(Counter)
    for record,count in hist.items():
        h = record[0]
        src[sent[h]&mask][h] += count
        dst[received[record]&mask][record] += count
    if any(sum(dst[key].values())!=sum(c.values()) for key,c in src.items()):
        return None
    return [(src[key],dst[key]) for key in sorted(src)]


def compatible(hist,commands,t,u,prior):
    sent,received = measurements(hist,commands,t,u)
    full = (1<<t)-1
    # Either old class can be the one active now. Its complement is unchanged.
    options = sorted({x for a in prior for x in (a,full^a)})
    matches = {}
    for s in options:
        mask = sum(7<<(3*r) for r in range(t) if s>>r&1)
        mask |= ((1<<u)-1)<<(3*t)
        part = group(hist,sent,received,mask)
        if part is not None:
            matches[s] = part
    assert matches
    return matches,group(hist,sent,received,((1<<u)-1)<<(3*t))


def score_edges(groups):
    factors = []
    for src,dst in groups:
        counts = Counter()
        for (h,z),n in dst.items():
            counts[h] += n
        pairs = sum(comb(m,2) for m in counts.values())
        if pairs and len(src)>1:
            factors.append((src,pairs,comb(sum(src.values()),2)))
    unit = lcm(*(d for _,_,d in factors))
    weights = defaultdict(Counter)
    for src,p,d in factors:
        scale = p*(unit//d)
        items = sorted(src.items())
        for i,(a,x) in enumerate(items):
            for b,y in items[i+1:]:
                weights[a][b] += scale*x*y
                weights[b][a] += scale*x*y
    return weights


def cut(weights,mask):
    return sum(w for x in mask for y,w in weights.get(x,{}).items() if y not in mask)


def improve(weights,seed):
    mask = set(seed)
    delta = {x:sum(w if (x in mask)==(y in mask) else -w for y,w in links.items())
             for x,links in weights.items()}
    while delta:
        x = max(delta,key=lambda i:(delta[i],-i))
        if delta[x]<=0:
            break
        delta[x] *= -1
        for y,w in weights[x].items():
            delta[y] += 2*w if (x in mask)!=(y in mask) else -2*w
        mask.symmetric_difference_update([x])
    return mask


def pilot(labels,mode,rng,matches,simple,t):
    if mode=='random':
        return {h for h in labels if rng.randrange(2)}
    groups = simple if mode=='balanced' else [g for part in matches.values() for g in part]
    weights = score_edges(groups)
    if mode=='linear':
        masks = ({h for h in labels if (h&f).bit_count()%2} for f in range(2<<t))
        return max(masks,key=lambda m:cut(weights,m))
    return improve(weights,{h for h in labels if h&1})


def components(labels,matches):
    parent = {h:h for h in labels}
    def root(x):
        while x!=parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    representative = {}
    for groups in matches.values():
        for src,dst in groups:
            anchor = min(src)
            for key in dst:
                other = representative.setdefault(key,anchor)
                a,b = root(other),root(anchor)
                parent[max(a,b)] = min(a,b)
            for sender in src:
                a,b = root(sender),root(anchor)
                parent[max(a,b)] = min(a,b)
    return {h:root(h) for h in labels},{k:root(v) for k,v in representative.items()}


def install(hist,commands,t,mode,src,dst):
    counts = defaultdict(Counter)
    code = {}
    for k,n in hist.items():
        v = dst[k]
        counts[k[0]][v] += n
        assert code.setdefault(v,k[1]&3)==k[1]&3
    weights = score_edges((c,{(0,0):sum(c.values())}) for c in counts.values())
    if mode=='affine':
        def forms():
            for f in range(2<<t):
                if all(((h^r)&f).bit_count()%2==0 for h,r in src.items()):
                    yield {r for r in code if (r&f).bit_count()%2}
        masks = forms()
    else:
        masks = ({r for r,c in code.items() if table>>c&1} for table in range(0,16,2))
        if mode!='pilots':
            masks = (improve(weights,m) for m in masks)
    best = max(masks,key=lambda m:cut(weights,m))
    command = {h for h,r in src.items() if r in best}
    forecast = {k:int(v in best) for k,v in dst.items()}
    return command,forecast


class Controller:
    def __init__(self,mode):
        self.mode = mode
        self.rng = Random(58001)
        self.prior = [0]
        self.commands = []

    def decide(self,hist):
        t,u = divmod(len(self.commands),3)
        matches,simple = compatible(hist,self.commands,t,u,self.prior)
        labels = sorted({h for h,z in hist})
        forecast = {}
        width = None
        if u==2:
            src,dst = components(labels,matches)
            mask,forecast = install(hist,self.commands,t,self.mode,src,dst)
            self.prior = [s|(1<<t) for s in matches]
            width = len(set(src.values()))
        else:
            mask = pilot(labels,self.mode,self.rng,matches,simple,t)
        self.commands.append(mask)
        return mask,forecast,sorted(matches),width
