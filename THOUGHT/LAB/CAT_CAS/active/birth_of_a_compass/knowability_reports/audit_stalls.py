"""Post-score audit of zero-information purchases, using no new target readings.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_aftermath.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, induce a measurement strategy from the cost of earlier decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from collections import Counter
from math import fsum
import json
import numpy as np

from active_reads import simulate,menu as old_menu
from aftermath import history,features,value
from aftermath_tasks import menu
from audit_aftermath import ROOT,open_record,ARCHIVE,OLD,digest


def read(name):
    raw = (ROOT/('aftermath_'+name+'.holo')).read_bytes()
    return open_record(raw,digest(raw),'compass.aftermath.'+name)


def diagnose():
    tree = read('policy')['rules']['live']
    assert tree[:2]==[8,19506154]
    prior = open_record((ROOT/'active_reads.holo').read_bytes(),ARCHIVE,OLD)
    examples = history(prior['trials'],simulate(old_menu())[0])
    names = {}
    for x,_,_ in examples:
        names.setdefault(x[0],set()).add(value(tree,x))
    print('sizes with differing predictions',sum(len(v)>1 for v in names.values()))
    for flag in (False,True):
        rows = [(f,y,b) for f,y,b in examples if (f[8]>tree[1])==flag]
        print('high agreement',flag,'visits, failed-prefix visits, cost sum',
              len(rows),sum(b for f,y,b in rows),sum(y for f,y,b in rows))
    direct = [y for f,y,b in examples if f[7]==0]
    print('one separating probe exists',Counter(direct))
    data = read('decisions')
    scores = json.loads((ROOT/'aftermath_ledger.json').read_bytes())['trials']
    for k,g in data.items():
        for a in g['rows'][0]:
            stalled = []
            for j,r in enumerate(g['rows']):
                n = g['n']
                for q,y,b in r[a]['trace']:
                    if n==b:
                        stalled.append(j)
                    n = b
            if stalled:
                print(k,a,'uninformative purchases',len(stalled),Counter(stalled))
                assert all(scores[k][j][a]['credit']==0 for j in stalled)
    k = 'terrace_130242'
    events = data[k]['rows'][3]['live']['trace']
    print('terrace 3',events)
    z = simulate(menu(k))[0]
    for q,y,n in events[:2]:
        z = z[z[:,q]==y]
        assert len(z)==n
    print('branch',features(z),'predicted future reads',value(tree,features(z)))
    unused = set(range(128))-{q for q,y,n in events[:2]}
    informative = []
    for q in unused:
        labels = np.unique(z[:,q])
        if len(labels)==1:
            continue
        cells = [z[z[:,q]==y] for y in labels]
        cost = fsum(len(t)*value(tree,features(t)) for t in cells if len(t)>1)
        informative.append((cost/len(z),q,len(cells),max(map(len,cells))))
    assert all(len(np.unique(z[:,q]))==1 for q,_,_ in events[2:])
    print('informative alternatives',len(informative),'best forecast, id, groups, max size',min(informative))


if __name__=='__main__':
    diagnose()
