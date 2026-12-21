"""Generate fresh tables, independently check every retained experiment's closure.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_roles.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generative role transfer and limits of free experimentation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible experiments and a worst-case theorem
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

from access import run
from audit_reference import Lab,geometry,verify,load_law,value,strict,sid
from replay_access import closure
from roles import explore,produce
from growth import mix,readout
from replay_growth import parse

HERE = Path(__file__).resolve().parent


def swap(n,a,b):
    return tuple(i^a^b if i in (a,b) else i for i in range(n))


def panels():
    ops = [tuple(range(5))]+[swap(5,3,i) for i in (0,1,2,4)]
    for i,w in enumerate(product(ops,repeat=5)):
        if i:
            yield 'star',i,'abc',w
    rng = Random(907149)
    pool = [tuple(swap(7,*rng.sample(range(7),2)) for _ in range(7)) for i in range(128)]
    for name,stocks in [('seven','abcd'),('reversed','adcb')]:
        for i,w in enumerate(pool):
            yield name,i,stocks,w


class Rename:
    def __init__(self,lab,alphabet):
        self.lab = lab
        self.key = str.maketrans(alphabet,lab.stocks)

    def read(self,c,q):
        return self.lab.read(c.translate(self.key),q.translate(self.key))

    def buy(self,c):
        self.lab.buy(c.translate(self.key))


def equivalent(w,r,bits):
    # Independent dynamic program for all attainable values at each size.
    # Check preservation of the entire named region, not just the lamp.
    for leaves,_ in r['rounds']:
        named = {value(w,q) for q,x in leaves if x}
        possible = {value(w,q) for q,x in leaves}
        layers = [possible]
        for d in (1,2):
            layers.append({w[b][a] for j in range(d) for a in layers[j] for b in layers[d-1-j]})
        retained = {value(w,q) for q in produce(leaves,bits,2)[0]}
        assert closure(w,named,set.union(*layers))==closure(w,named,possible|retained)


def reuse(w,stocks,r):
    # A failed control added no names when fully checked. Its value
    # can still be an operand in a subsequent productive control.
    ds = set()
    available = set(map(sid,stocks))
    available_names = {0}
    for q in r['used']:
        active = closure(w,available_names,available)
        x = value(w,q)
        after = closure(w,active,available|{x})
        if active==after:
            ds.add(q)
        else:
            tree = parse(q)
            if any(parse(t) in tree for t in ds):
                return q,sorted(t for t in ds if parse(t) in tree)
        available_names = after
        available.add(x)
    return None


def collect():
    old = load_law()
    trained = json.loads((HERE/'role_law.json').read_text())
    (rule,) = trained['native']['fits']
    (wrong,) = trained['reverse']['fits']
    scores = {}
    digests = {}
    for panel,i,stocks,w in panels():
        entry = scores.setdefault(panel,dict(minimum=0,arms={},examples={}))
        states,bound = geometry(w,stocks)
        entry['minimum'] += bound
        outcomes = {}
        for arm in ['roles','full','reverse','pairs','literal','empty']:
            lab = Lab(w,stocks)
            if arm in ('roles','full','reverse'):
                r = explore(lab,stocks,old,dict(roles=rule,full=None,reverse=wrong)[arm])
            else:
                bank = {'pairs':[mix(a,b) for a,b in product(stocks,repeat=2)],
                        'literal':trained['literal'],'empty':[]}[arm]
                r = run(lab,stocks,old,bank)
            verify(lab,r,states,bound)
            cost = len(lab.active)-1
            outcomes[arm] = cost if r['model'] else None
            record = entry['arms'].setdefault(arm,dict(total=Counter(),status=''))
            record['status'] += str(cost) if r['model'] else 'X'
            t = record['total']
            t[r['status']] += 1
            t['paid'] += cost
            t['at_minimum'] += r['model'] is not None and cost==bound
            for key in ('reads','operations','query_bytes','reused','examined','generated'):
                t[key] += r.get(key,0)
            t['tried'] += len(r['used'])
            if arm=='roles':
                equivalent(w,r,rule)
                k = strict(w,stocks,states,r,old,r['used'])
                if k>t['depth']:
                    entry['examples']['chain'] = i,r
                    t['depth'] = k
                t['multi'] += k>=2
                for _,_,reads,ops,paid in r.get('ablation',[]):
                    t['ablation_reads'] += reads
                    t['ablation_operations'] += ops
                    t['ablation_paid'] += paid
                alphabet = 'qzkt'[:len(stocks)]
                rename_lab = Lab(w,stocks)
                renamed = explore(Rename(rename_lab,alphabet),alphabet,old,rule)
                assert renamed['status']==r['status']
                assert rename_lab.digest.digest()==lab.digest.digest()
                assert rename_lab.answers==lab.answers
                same = reuse(w,stocks,r)
                if same:
                    t['failed_before_useful'] += 1
                    entry['examples'].setdefault('reuse',(i,same,r))
                main = r
            digests.setdefault((panel,arm),sha256()).update(json.dumps([i,r],sort_keys=True).encode())
        if outcomes['full'] is not None and outcomes['roles'] is not None:
            assert outcomes['full']==outcomes['roles'],(panel,i,outcomes)
        if None not in outcomes.values():
            for other in ('pairs','literal','reverse'):
                gap = outcomes[other]-outcomes['roles']
                key = 'wins_' if gap>0 else 'losses_' if gap<0 else 'ties_'
                entry['arms']['roles']['total'][key+other] += 1
                if gap>0:
                    entry['examples'].setdefault(other,(i,outcomes,main))
    for (panel,arm),h in digests.items():
        scores[panel]['arms'][arm]['hash'] = h.hexdigest()
    return scores


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['record'],['check']):
        raise SystemExit('use record or check with assertions')
    scores = collect()
    path = HERE/'role_results.json'
    report = json.dumps(scores,sort_keys=True,separators=(',',':'))+'\n'
    if sys.argv[1]=='record':
        with path.open('x') as f:
            f.write(report)
    assert path.read_text()==report
    for key,g in scores.items():
        print(key,g['minimum'])
        for arm,data in g['arms'].items():
            print(arm,dict(data['total']))
