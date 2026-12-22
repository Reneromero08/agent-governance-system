"""Rebuild every transported forecast and check shared prefixes against hidden permutations.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_pullback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring reversible motion from shared distinctions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
from itertools import combinations
from math import comb
from time import process_time
import json

from audit_pullback import ROOT, CAP, PLAN, pack, digest, STREAM, TARGET, RIVALS
from verify_appeal import Source, Target
from verify_return_lens import Test, open_record, next_word


def transform(w, a, move):
    return next_word(w+(a.swapcase() if move else ''), a)


def check_exchange(test, row):
    log = row['out']['history']
    table = [r['column'] for r in log]
    paths = row['d']['paths']
    nodes, decisions, saved = set(), {}, 0
    for i, (canon, actual) in enumerate(zip(row['d']['canonical'],paths,strict=True)):
        keep, key = set(range(test.n)), ()
        for (k, value), (q, bit) in zip(canon,actual,strict=True):
            assert value == table[k][i] and bit == table[q][i]
            # No worker-dependent choice within a shared observable history.
            assert decisions.setdefault(key,(k,q)) == (k,q)
            yes = {v for v in keep if table[k][v] == '1'}
            def legal(j):
                subset = {v for v in keep if table[j][v] == '1'}
                return subset == yes or subset == keep-yes
            lens = [len(r['word']) for r in log]
            allowed = [j for j in range(len(log)) if lens[j] < lens[k] and legal(j)]
            assert q == min(allowed, key=lambda j:(lens[j],j), default=k)
            if k != q:
                moving = not log[0]['word']
                saved += (test.measure(log[k]['word'],moving)[1][i] -
                          test.measure(log[q]['word'],moving)[1][i])
                if yes and yes != keep:
                    nodes.add(key)
            keep = {v for v in keep if table[k][v] == value}
            key += ((q,bit),)
    assert len(nodes) == row['nodes']
    return saved


def check_forecast(test, log, row, marginal):
    a, w = row['edit'], row['parents'][0]
    before = {r['word']: r['column'] for r in log}
    blocks = Counter(zip(*(r['column'] for r in log)))
    after = set(zip(*(r['column'] for r in log+[row])))
    assert row['split'] == (len(after)-len(blocks))/sum(m>1 for m in blocks.values())
    pinned = ('word','edit','transport','p','table','estimate','considered','pruned')
    assert digest(pack({k:row[k] for k in pinned})) == row['prediction_pin']
    samples = []
    if row['transport']:
        assert test.sizes(row['word']) == [test.sizes(w)[i] for i in test.bank[a]]
        idx = []
        if not marginal:
            for r in log:
                if r.get('transport') and r['edit'].upper() == a.upper():
                    idx.append(r['word'] if r['edit'] == a else r['parents'][0])
        covered, counts = set(), {}
        for members, k in row['table']:
            v = members[0]
            assert members == [i for i in range(test.n)
                               if all(before[t][i] == before[t][v] for t in idx)]
            assert not covered.intersection(members)
            covered.update(members)
            assert k == sum(before[w][test.bank[a][i]] == '1' for i in members)
            assert k == sum(row['column'][i]=='1' for i in members)
            for i in members:
                counts[i] = len(members), k
        assert len(covered) == test.n
    else:
        assert row['table'] == []
    for code, m in blocks.items():
        if m < 2:
            continue
        if row['transport']:
            i = next(i for i in range(test.n) if tuple(r['column'][i] for r in log)==code)
            n,k = counts[i]
            samples.append(sum(comb(k,t)*comb(n-k,m-t) for t in range(1,m))/comb(n,m))
        else:
            samples.append((m-1)/(m+1))
    assert abs(row['p']-sum(samples)/len(samples)) < 1e-12


class Audit:
    def history(self, bank, moving=False):
        if len(bank) == 1 or 'transport' not in bank[1]:
            return Test.history(self, bank, moving or not bank[0]['word'])
        assert len(bank) <= 11 and bank[0]['word'] == self.origin
        costs, levels = [], {}
        pairs = list(combinations(range(self.n), 2))
        for i,r in enumerate(bank):
            w = r['word']
            bits, cost = self.measure(w,False)
            costs.append(cost)
            assert bits == r['column']
            if i:
                parent, = r['parents']
                assert transform(parent,r['edit'],r['transport']) == w and 0<len(w)<=16
                assert r['level'] == levels[parent]+1
            levels[w] = r.get('level',0)
            lost = [(a,b) for a,b in pairs if bits[a]!=bits[b]]
            assert r['witness'] == (list(lost[0]) if i and lost else [])
            assert r['gain'] == (len(lost)/len(pairs) if i else 0)
            pairs = [(a,b) for a,b in pairs if bits[a]==bits[b]]
        return pairs, costs

    def shortest(self, history):
        target = {r['word']: r['witness'] for r in history if r['witness']}
        layer, seen, distances = [self.origin], {self.origin}, {}
        for d in range(11):
            for u in layer:
                mask = self.measure(u, False)[0]
                for w,(i,j) in target.items():
                    if mask[i]!=mask[j]:
                        distances.setdefault(w,d)
            if len(distances)==len(target):
                break
            nxt = []
            for u in layer:
                for move in (True,False):
                    for a in 'XYxy':
                        v = transform(u,a,move)
                        if v and len(v)<=16 and v not in seen and len(seen)<100000:
                            seen.add(v)
                            nxt.append(v)
            layer = nxt
        return {w:distances.get(w) for w in target}

    def audit(self, ep, states):
        rows = ep['rows']
        hits = self.grade(rows, ep.get('cert'))
        for a, row in rows.items():
            if 'out' not in row:
                continue
            saved = check_exchange(self,row)
            if a == 'live':
                saving = saved
            if a in states:
                assert states[a] == row['incoming']
                if a in STREAM:
                    states[a] = row['outgoing']
                if a == 'frozen':
                    assert row['outgoing'] == row['incoming']
            log = row['out']['history']
            assert row['bill']['updates'] == (len(log)-1 if a in states and a!='frozen' else 0)
            if a not in ('rotation','pair','motion'):
                for i in range(1,len(log)):
                    check_forecast(self,log[:i],log[i],a=='global')
        for f in ep.get('cert',{}).get('forks',{}).values():
            for fork in f.values():
                log = fork['out']['history']
                for i in range(1,len(log)):
                    check_forecast(self,log[:i],log[i],False)
        return hits, saving


class Learning(Audit, Source):
    pass


class Testing(Audit, Target):
    pass

def read(kind, n):
    lines = (ROOT/('pullback_'+kind+'.jsonl')).read_bytes().splitlines()
    assert len(lines) == n
    eps = [json.loads(x) for x in lines]
    end = eps[-1]['rows']['live']
    state = open_record((ROOT/('pullback_'+kind+'.holo')).read_bytes(),
                        end['out']['trace'][-1][-1], 'compass.reflex.v1')
    assert digest(pack(state['weights'])) == end['outgoing']
    assert state['history'] == end['out']['history']
    return eps


def verify():
    assert __debug__
    t = process_time()
    cfg, cap, pairs = [json.loads(p.read_bytes()) for p in
                       (CAP, ROOT/'pullback_capability.result.json', ROOT/'pullback_pairs.json')]
    assert cap['plan_sha256'] == digest(CAP.read_bytes())
    assert pairs['plan_sha256'] == digest(PLAN.read_bytes())
    old = json.loads((ROOT/'reflex_capability.plan.json').read_bytes())
    slot = open_record((ROOT/'protocol_language.holo').read_bytes(), old['packet022'],
                       'compass.protocol-language.v1')['slot']
    pin = json.loads((ROOT/'orbit_capability.plan.json').read_bytes())['initial_checkpoint']
    warm = open_record((ROOT/'reflex_warm.holo').read_bytes(), pin, 'compass.reflex.v1')
    w = digest(pack(warm['weights']))
    source = {a:w for a in STREAM}
    costs = {a: Counter() for a in STREAM}
    for j, ep in enumerate(read('training', cfg['training'])):
        Learning(1000*cfg['source']+j,slot).audit(ep,source)
        for a in STREAM:
            costs[a].update(ep['rows'][a]['bill'])
    for key in cfg['holdouts']:
        _, kind, seed = key.split('_')
        totals, bills = Counter(), {}
        states = dict(source, source=source['live'], frozen=source['live'], warm=w)
        depths, nodes, weights, savings = [], 0, 0, 0
        for j, ep in enumerate(read(kind, cfg['devices'])):
            rows, cert = ep['rows'], ep['cert']
            hits, saved = Testing(kind,1000*int(seed)+j,slot).audit(ep,states)
            savings += saved
            assert set(hits) == set(TARGET) | {a+'_balance' for a in TARGET}
            assert rows['live_balance'] == rows['rename_balance']
            totals.update(hits)
            for a in hits:
                base = a.removesuffix('_balance')
                setup = costs.get(base, costs['live'] if base in ('source','frozen') else {})
                bills.setdefault(a, Counter(setup)).update(rows[a]['bill'])
            depths.append(cert['depth'])
            weights += cert['weight']
            nodes += rows['live']['nodes']
        s = cap['strata'][key]
        assert s['wins'] == dict(totals) and s['bills'] == bills
        assert s['depths'] == depths
        diff = totals['live']-totals['global']
        assert s['values'] == dict(transfer=totals['source']-totals['warm'],
             structural=diff, learning=totals['live']-max(totals['frozen'],totals['direct']),
             weight_link=weights, depth_three=sum(d>=3 for d in depths), exchange=nodes)
        p = pairs['rows'][key]
        assert p['signal'] == max(0,diff) and p['noise'] == 0 and p['valid']
        assert s['best'] == max(RIVALS, key=totals.get)
        for side, arm in [('baseline',s['best']), ('candidate','live')]:
            assert p[side] == dict(costs=bills[arm],value=totals[arm])
        for a, v in cfg['criteria'].items():
            assert s['checks'][a] == (s['values'][a] >= v)
        print(key, 'verified. Steps saved by live substitutions',savings)
    assert cap['verdict'] == {k: all(row['checks'][k] for row in cap['strata'].values())
                              for k in cfg['criteria']}
    print('independent verification CPU',process_time()-t)


if __name__ == '__main__':
    verify()
