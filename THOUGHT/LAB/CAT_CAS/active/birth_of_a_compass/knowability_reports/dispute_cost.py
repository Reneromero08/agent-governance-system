"""Reconstruct paid proof sets independently from the direct execution transcripts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B dispute_cost.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating measurements from incompatible past worlds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible experiments with priced references
"""
from collections import Counter,defaultdict
import json
from access import run
from audit_reference import Lab,load_law
from audit_dispute import HERE,stream


def demands(r):
    # Expand the required positive and negative observations from scratch.
    flags = {}
    def add(x,i,bit=1):
        c,p = r['steps'][i]['probe']
        key = (c,p.replace('?',x))
        assert flags.setdefault(key,bit)==bit
    m = r['model']
    for j,x in enumerate(m['samples']):
        add(x,j)
        for k in range(j):
            add(x,k,0)
        for k,y in enumerate(m['samples']):
            add('+'+x+y,m['table'][j][k])
    for c,i in zip('abc',m['stocks']):
        add(c,i)
    return sorted(flags,key=lambda q:(q[0]!='a',len(q[1]),q)),flags


def main():
    law = load_law()
    rows = list(map(json.loads,(HERE/'dispute_stream.jsonl').read_text().splitlines()))
    tables,totals,distinct = {},defaultdict(Counter),set()
    for tick,(row,(panel,w)) in enumerate(zip(rows,stream(),strict=True),1):
        assert tick==row['tick'] and panel==row['panel']
        lab = Lab(w,'abc')
        r = run(lab,'abc',law)
        assert lab.digest.hexdigest()==row['arms']['direct']['digest']
        tables[tick] = demands(r)
        sequential = row['traces']['sequential']['selected']
        assert row['traces']['live']['selected']==sequential
        required = set(lab.answers if sequential==tick else tables[sequential][0])
        lamps = set(lab.active if sequential==tick else [c for c,_ in required])
        def tariff(keys,active):
            return sum(1+2*q.count('+') for _,q in keys)+512*len(active-{'a'})
        core = tariff(required,lamps)
        t = totals[panel]
        t.update(core=core,hits=int(sequential!=tick),five=int(row['links']==5))
        for a in ['live','sequential']:
            sim = Lab(w,'abc')
            z = row['traces'][a]
            def ask(c,q):
                if c not in sim.active:
                    sim.buy(c)
                if (c,q) not in sim.answers:
                    sim.read(c,q)
                return sim.answers[c,q]
            for q,b,_,_ in z['splits']:
                assert ask('a',q)==b
                distinct.add(q)
                t.update(splits=1,embedded=int(('a',q) in required))
            for i,cost,success in z['attempts']:
                start = tariff(sim.answers,set(sim.active))
                keys,bits = tables[i]
                ok = all(ask(*k)==bits[k] for k in keys)
                assert success==ok and cost==tariff(sim.answers,set(sim.active))-start
                t[a+'_fail'] += int(not ok)
            if sequential==tick:
                for k,b in lab.answers.items():
                    assert ask(*k)==b
            arm = row['arms'][a]
            assert sim.digest.hexdigest()==arm['digest']
            assert required<=set(sim.answers) and lamps<=set(sim.active)
            extra = tariff(set(sim.answers)-required,set(sim.active)-lamps)
            assert arm['bill']==core+extra+arm['virtual']
            t[a+'_extra'] += extra
            t[a+'_virtual'] += arm['virtual']
        t['best_direct'] += row['arms']['prepay']['bill']
    for panel,t in totals.items():
        print(panel,dict(t))
    print('distinct recipes by number of operations',Counter(q.count('+') for q in distinct))
    print('detector depths',Counter(r['strict'] for r in rows))
    print('branch dependence',Counter(r['links'] for r in rows))
    print('peak serialized bytes',max(r['memory'] for r in rows))


if __name__=='__main__':
    main()
