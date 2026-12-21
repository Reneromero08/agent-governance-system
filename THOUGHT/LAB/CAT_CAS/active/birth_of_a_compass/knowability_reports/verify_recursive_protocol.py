"""Reconstruct local effects and certify every comparison using the parity identity.

FRAME: readout
OFF-FRAME: anonymous joint dispatcher tests learned from local measurements
CARRIER: catalytic_tape
REPRO: python3 -B audit_recursive_protocol.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing whether a retained observation causes a second language expansion
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
import json
from collections import Counter
from functools import lru_cache
from itertools import product,combinations
from random import Random
from time import process_time
from audit_vantage import ROOT,pack,digest,open_record
from verify_protocol_language import make,columns,decode
from audit_recursive_protocol import read_plan


def load(name):
    return json.loads((ROOT/name).read_bytes())


def profile(kind,seed,j,word):
    # Reconstruct the bench through the independent 022 checker.
    rng = Random(1000*seed+j)
    secret = [rng.randrange(8) for _ in range(4)]
    flip = rng.randrange(2)
    period = dict(training=3,ring5=5,grid7=7,layer5=5)[kind]
    sensitive = []
    for i in range(4):
        reps = [make(rng,kind,period) for _ in range(4)]
        if any(columns(p,period)(word) for p in reps):
            sensitive.append(secret[i])
        else:
            sensitive.append(None)
    return sensitive,flip


def forms(tree):
    op,a,b = tree
    if op=='leaf':
        return ((1,a,b),)
    x,y = forms(a),forms(b)
    def inv(z):
        return tuple((-s,i,h) for s,i,h in z[::-1])
    return {'join':x+y,'difference':x+inv(y),'transport':x+y+inv(x),
            'commutator':x+y+inv(x)+inv(y)}[op]


@lru_cache(None)
def syntax(indices):
    if len(indices)==1:
        return {((1,indices[0]),)}
    out = set()
    def back(v):
        return tuple((-s,i) for s,i in reversed(v))
    for h in range(1,len(indices)):
        for u,v in product(syntax(indices[:h]),syntax(indices[h:])):
            for w in [u+v,u+back(v),u+v+back(u),u+v+back(u)+back(v)]:
                if len(w)<=4:
                    out.add(w)
    return out


@lru_cache(None)
def all_forms(classes):
    expr = []
    for n in range(2,5):
        for ix in combinations(range(4),n):
            for choices in product(classes,repeat=n):
                h = dict(zip(ix,choices))
                for t in syntax(ix):
                    expr.append(tuple((s,i,h[i]) for s,i in t))
    return sorted(expr,key=lambda x:(len(x),x))


def encode(term,views):
    return ''.join('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'[
        (s<0)*32+8*i+views[i]] for s,i,h in term)


def match(view,term,sensitive,flip):
    # Every recorded local net power must be 0 or +/-1. Repetition
    # inside a transport or commutator cancels on independent stations.
    power = [0]*4
    for s,i,h in term:
        power[i] += s
    assert all(abs(p)<=1 for p in power)
    success = all(power) and view==sensitive
    return str(flip) if success else '?'


def verify_fit(logs,tree,devices,erase=False):
    tables = []
    offsets = []
    classes = set()
    for log,(sensitive,flip) in zip(logs,devices,strict=True):
        pilots = [[i,j,1+int(not erase and sensitive[i]==j)]
                  for i,j in product(range(4),range(8))]
        assert log['p']==pilots
        tables.append([[p[2] for p in pilots if p[0]==i] for i in range(4)])
        classes.update(v for i,j,v in pilots)
        base = [encode([(1,i,0)],[j]*4)+'?' for i,j,v in pilots]
        assert log['q'][:32]==base
        offsets.append(32)
    choices = all_forms(tuple(sorted(classes)))
    assert len(choices)<=640
    scores = []
    best = 0
    win = None
    for term in choices:
        result = ''
        for k,table in enumerate(tables):
            if any(h not in table[i] for _,i,h in term):
                result += '-'
                continue
            views = [None]*4
            for s,i,h in term:
                views[i] = table[i].index(h)
            answer = match(views,term,*devices[k])
            assert logs[k]['q'][offsets[k]]==encode(term,views)+answer
            offsets[k] += 1
            result += '0' if answer=='?' else '1'
        scores.append(result)
        if result.count('1')>best:
            best = result.count('1')
            win = term
    assert (forms(tree) if tree else None)==win
    return dict(classes=sorted(classes),scores=scores,best=best),offsets


def check_arm(arm,log,dev,seed,j,tree,erased):
    sensitive,flip = dev
    order = [list(range(8)) for i in range(4)]
    if arm=='shuffle':
        rng = Random(1000000000+seed*1000+j)
        for v in order:
            rng.shuffle(v)
    for i,u,v in log['p']:
        assert v==1+int(arm!='erase' and order[i][u]==sensitive[i])
    offset = 0
    scan = False
    if arm=='blind':
        options = list(product(range(8),repeat=4))
        Random(2000000000+seed*1000+j).shuffle(options)
        term = [(1,i,0) for i in range(4)]
        assert not log['p']
        for k,v in enumerate(options[:640]):
            verdict = match(list(v),term,sensitive,flip)
            assert log['q'][k]==encode(term,v)+verdict
            if verdict!='?':
                break
        assert len(log['q'])==k+1
        assert log['guess']==(None if verdict=='?' else flip)
        return
    if arm=='deletion':
        assert log['q']==[encode([(1,i,0)],[u]*4)+'?' for i,u in product(range(4),range(8))]
        assert log['guess'] is None
        return
    if arm=='cold':
        tree = log['tree']
        s,offsets = verify_fit([log],tree,[dev])
        assert digest(pack(s))==log['trace'] and len(s['scores'])==log['programs']
        offset = offsets[0]
    elif arm=='training_cut':
        tree = erased
    if arm=='direct':
        term = [(1,i,2) for i in range(4)]
    else:
        term = forms(tree) if tree else []
    table = {(i,u):v for i,u,v in log['p']}
    views = [None]*4
    asked = []
    for sign,i,h in term:
        if views[i] is None:
            for u in range(8):
                asked.append([i,u,table[i,u]])
                if table[i,u]==h:
                    views[i] = u
                    break
            else:
                break
    else:
        scan = bool(term)
    if arm!='cold':
        assert log['p']==asked
    expected = match(views,term,sensitive,flip) if scan else '?'
    assert log['q'][offset:]==([encode(term,views)+expected] if scan else [])
    assert log['guess']==(None if expected=='?' else flip)


def verify():
    start = process_time()
    plan,rules,parent = read_plan()
    word = decode(parent)[0]
    train = load('recursive_acquisition.json')
    assert train['live']==train['rename']
    t = [profile('training',rules['train_seed'],j,word) for j in range(8)]
    for name in ('live','erase'):
        d = train[name]
        checked,offsets = verify_fit(d['logs'],d['op'],t,name=='erase')
        assert checked==d['search'] and offsets==[len(v['q']) for v in d['logs']]
    tree = train['live']['op']
    packet = open_record((ROOT/'recursive_protocol.holo').read_bytes(),train['pin'],
                         'compass.recursive-protocol.v1')
    assert packet==dict(operation=tree,parent=rules['parent_sha256'])
    cap = load('recursive_capability.result.json')
    costs = load('recursive_protocol_pairs.json')
    data = list(map(json.loads,(ROOT/'recursive_protocol_stream.jsonl').read_bytes().splitlines()))
    assert len(data)==288
    # A proper subset leaves at least one bit free, so every projected
    # assignment has the same multiplicity under both parity choices.
    for mask in range(15):
        assert Counter(i&mask for i in range(16) if i.bit_count()%2)==Counter(
            i&mask for i in range(16) if not i.bit_count()%2)
    ok = train['live']['search']['best']==8 and train['erase']['search']['best']==0
    ok &= bool(tree) and {i for s,i,h in forms(tree)}==set(range(4))
    for index,key in enumerate(plan['holdouts']):
        kind,seed = key.split('_')
        seed = int(seed)
        counts = Counter()
        bills = {}
        for j,(k,idx,items) in enumerate(data[96*index:96*(index+1)]):
            assert (k,idx)==(key,j) and items['live']==items['rename']
            assert items['live']['p']==items['deletion']['p']
            dev = profile(kind,seed,j,word)
            for a,log in items.items():
                check_arm(a,log,dev,seed,j,tree,train['erase']['op'])
                counts[a] += log['guess'] is not None
                bills.setdefault(a,[]).append(log)
        for a,logs in bills.items():
            orig = train['erase' if a=='training_cut' else 'live']
            if a not in ('direct','cold'):
                logs = logs+orig['logs']
            p = sum(len(e['p']) for e in logs)
            q = sum(len(e['q']) for e in logs)
            z = cap['strata'][key]['bills'][a]
            assert p==z['pilots'] and q==z['joint'] and p+q==z['calls']
            assert z['members']==p*8+q*32
            assert z['raw_letters']==6*(p+sum(len(w)-1 for e in logs for w in e['q']))
            ok &= all(z[u]<=limit for u,limit in plan['caps'].items())
        assert counts==cap['strata'][key]['counts']
        ok &= counts['live']==96 and counts['deletion']==counts['training_cut']==0
        ok &= max(counts[a] for a in ('shuffle','blind','erase'))<=24
        row = costs['rows'][key]
        assert row['candidate']['value']==cap['strata'][key]['bills']['live']['calls']
        rivals = [cap['strata'][key]['bills'][a]['calls'] for a in ('direct','cold') if counts[a]==96]
        if rivals:
            assert row['baseline']['value']==min(rivals)
        print(key,counts)
    assert bool(ok)==cap['capability_pass']
    print('independent capability',ok,'seconds',process_time()-start)


if __name__=='__main__':
    assert __debug__
    verify()
