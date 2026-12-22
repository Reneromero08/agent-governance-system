"""Independent ledger accounting. No selection, model calls or new experiments.

FRAME: readout
OFF-FRAME: active cross-encoder retrieval from reference similarities, 16 binary answers
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B kauri_audit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, compose experiments from communication failures across independent encoders
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite candidates, no deployment or unconstrained communication claim
"""
import base64
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import zlib
import numpy as np

ROOT = Path(__file__).parent


def read(name):
    return json.loads((ROOT/name).read_bytes())


def check():
    results = read('kauri_results.json')
    pairs = read('kauri_pairs.json')
    pin = hashlib.sha256((ROOT/'kauri.holo').read_bytes()).hexdigest()
    assert results['pin']==pin=='c8b9f96cb3e238d0cfe8b3c0608ce2b6d6a873659825ba1dcca46267df413fc8'
    record = read('kauri.holo')['geometry']['coordinates']
    live = record['search']['live']
    assert live['chain']==[57] and live['ledger'][57]['ancestor'] is None
    assert record['search']['shuffle']['ledger'][57]['tree']==live['ledger'][57]['tree']
    assert all(len(v['ledger'])==96 for v in record['search'].values())
    for n,(bank,case) in enumerate(zip(('CB','DA'),sorted(results['panels']),strict=True)):
        blob = (ROOT/('kauri_bank_'+bank+'.json')).read_bytes()
        entry = results['panels'][case]
        assert hashlib.sha256(blob).hexdigest()==entry['archive']
        sender,receiver = json.loads(blob)
        assert sender['alias']+receiver['alias']==bank
        raw = zlib.decompress(base64.b64decode(sender['payload']))
        assert hashlib.sha256(raw).hexdigest()==sender['pin']
        a = np.frombuffer(raw,dtype='<f4').reshape(sender['shape']).astype(float)
        order = np.random.default_rng(92081+n)
        hit = defaultdict(set)
        ceiling = []
        proposals = []
        total = np.zeros(3,dtype=int)
        for panel,row in enumerate(entry['reports']):
            rp,sp = order.permutation(128),order.permutation(128)
            truth = row['truth']
            assert np.array_equal(rp[truth],sp)
            signs = a[128*(panel+1)+sp]@a[:128].T>0
            ceiling.append(len(set(map(tuple,signs))))
            assert ceiling[-1]==row['l0']
            arms = row['arms']
            for name,arm in arms.items():
                known = {}
                count = 0
                for i,(bits,pred) in enumerate(zip(arm['bits'],arm['pred'],strict=True)):
                    # Same response history entails the same deterministic guess.
                    assert known.setdefault(tuple(bits),pred)==pred
                    if pred==truth[i]:
                        hit[name].add((panel,i))
                        count += 1
                assert count==arm['score']
            assert arms['live']==arms['inline']==arms['shuffle']
            assert arms['wrong-target']['pred']==arms['live']['pred'][1:]+arms['live']['pred'][:1]
            assert not row['inductive_link'] and not any(r['credit'] for r in row['rescues'])
            r = arms['live']
            u = len(set(map(tuple,r['bits'])))
            v = len(set(r['pred']))
            w = r['score']
            assert 128>=u>=v>=w
            total += [u,v,w]
            proposals.append([u,v,w])
        baseline = max(entry['reports'][0]['baselines'],key=lambda x:len(hit[x]))
        flat = hit['no-feedback']
        h = hit['live']
        b = hit[baseline]
        verdict = pairs['rows'][case]
        assert len(h)==verdict['candidate']['value'] and len(b)==verdict['baseline']['value']
        assert all(x<128 for x in ceiling)==verdict['valid']
        assert verdict['signal']==verdict['noise']==0
        print(bank,'L0',ceiling,'transcripts/guesses/correct',proposals,total.tolist())
        print('lost in three counts',np.subtract([256,*total[:2]],total).tolist())
        print('vs',baseline,len(h-b),len(b-h),'vs no feedback',len(h-flat),len(flat-h))
        print('best ties',[x for x in entry['reports'][0]['baselines'] if len(hit[x])==len(b)])


if __name__=='__main__':
    assert __debug__
    check()
