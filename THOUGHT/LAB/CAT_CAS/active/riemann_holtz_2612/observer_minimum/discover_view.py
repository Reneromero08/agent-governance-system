"""Reconstruct explanatory views from the checked traces.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B discover_view.py
"""
import json
from pathlib import Path
from discover_cases import cases
from discover_audit import run

HERE=Path(__file__).resolve().parent


def frames():
    panels=json.loads((HERE/'discover_costs.json').read_text())['panels']
    devices=list(cases(28111))
    examples=[]
    for d in (7,4,23,25):
        graph,bits,reset=devices[d]
        ids=[run(graph,0,w) for w in reset]
        pos=sorted(set(ids))
        groups=[[s for s in pos if bits[s]==v] for v in (0,1)]
        trace=[]
        def name(k):
            return 'off' if d==4 and k==graph[0][1] else k
        def snap():
            return dict(groups=[list(map(name,g)) for g in groups])
        arm,=[r for r in panels[d]['runs'] if r['local'] and not r['order']]
        for i,j,word in arm['splits']:
            p,q=ids[i],ids[j]
            g,=[g for g in groups if p in g and q in g]
            trace.append(dict(**snap(),p=name(p),q=name(q),word=word))
            pair=[[s for s in g if bits[run(graph,s,map(int,word))]==b] for b in (0,1)]
            assert p in pair[0] and q in pair[1]
            groups[groups.index(g)]=pair[0]
            groups.append(pair[1])
        assert len(groups)==(2 if d==25 else panels[d]['classes'])
        trace.append(snap())
        examples.append(trace)
    return json.dumps(examples,separators=(',',':'))


if __name__=='__main__':
    assert __debug__ and 'const examples='+frames()+';' in (HERE/'discover.html').read_text()
