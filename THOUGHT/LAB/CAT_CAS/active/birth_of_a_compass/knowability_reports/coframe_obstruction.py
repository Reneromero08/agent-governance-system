"""Post-hoc ambiguity certificates and recovery counts without changing the score.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_coframe.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compiling signed observations into new experiments and predicting unseen compositions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
import json

from audit_coframe import ROOT, CAP, digest, pack, verify
from coframe_world import generate, interventions


def trace(links, signs, word):
    vertex, flip, edges = 0, 0, []
    for a in word:
        dest = links[a][vertex]
        edges.append((a,min(vertex,dest),max(vertex,dest)))
        flip ^= signs[a][vertex]
        vertex = dest
    return vertex,flip,edges


def obstruction(key, cfg):
    _,family,s = key.split('_')
    kind,d = family[:-2],int(family[-2:])
    bills = Counter()
    lines = (ROOT/('coframe_'+family+'.jsonl')).read_bytes().splitlines()
    for j,line in enumerate(lines):
        ep = json.loads(line)
        seed = 1000*int(s)+j
        g,b,_ = generate(kind,d,seed)
        words = interventions(seed,d,cfg['tests'])
        assert digest(pack(words))==ep['test_pin']
        live,c = ep['rows']['live'],ep['cert']
        log = live['log']
        observations = {r['word']:trace(g,b,r['word']) for r in log}
        seen = {e for _,_,edges in observations.values() for e in edges}
        bills['deep_axes'] += sum(v[2]>=3 for v in c['first'].values())
        bills['reached'] += any(v[1]>=3 for v in c['first'].values())
        bills['all_axes'] += len({r['state'] for r in log})==d
        for i,f in c['forks'].items():
            i = int(i)
            again = f['operand']['log'][i+1:]
            bills['fork_pairs'] += 1
            bills['same_word'] += any(r['word']==log[i]['word'] for r in again)
            bills['immediate'] += bool(again) and again[0]['word']==log[i]['word']
            bills['gradient_changes'] += ([r['word'] for r in log] !=
                                          [r['word'] for r in f['weight']['log']])
        for e in c['links']:
            i,k = e['parent'],e['child']
            alt = c['forks'][str(i)]['operand']['log']
            bills['links'] += 1
            for name,sub in [('by_step',alt[:k+1]),('by_end',alt)]:
                bills[name] += any(r['state']==log[k]['state'] for r in sub)
        checked = {}
        for w,ans in zip(words,live['answers'],strict=True):
            v,sign,path = trace(g,b,w)
            assert (ans=='+') == set(path).issubset(seen)
            if ans=='+':
                continue
            bills['abstain'] += 1
            odd = [e for e,n in Counter(path).items() if n%2 and e not in seen]
            if not odd:
                bills['open'] += 1
                continue
            edge = odd[0]
            if edge not in checked:
                a,u,z = edge
                other = {letter:vals[:] for letter,vals in b.items()}
                for x in {u,z}:
                    other[a][x] ^= 1
                assert all(trace(g,other,q)==res for q,res in observations.items())
                checked[edge] = other
            assert trace(g,checked[edge],w)==(v,1-sign,path)
            bills['ambiguous'] += 1
    return bills


if __name__ == '__main__':
    assert __debug__
    verify('CoframeParity','811e17b609deb47304a5844e44e6a99db097c0c5c76324c2b7088b624f4e0df1',
           2,'tag mask w = true','tag mask w = false')
    cfg = json.loads(CAP.read_bytes())
    total = Counter()
    for key in cfg['holdouts']:
        counts = obstruction(key,cfg)
        total.update(counts)
        print(key,counts)
    print('all',total)
