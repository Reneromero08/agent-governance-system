"""Post-protocol distinction between trusted qubit and Bell tests.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B singlet_bell.py --verify
"""
from pathlib import Path
from itertools import combinations,product
import hashlib
import json
import sys
import numpy as np
from singlet import LOG
from singlet_check import X,Y,Z,I,close

OUT=LOG.with_name('singlet_bell.json')


def audit():
    # Enumerate deterministic assignments. Convex mixtures obey the bound.
    assert {a*(b+d)+c*(b-d) for a,b,c,d in product((-1,1),repeat=4)}=={-2,2}
    B=(Z+X)/np.sqrt(2)
    D=(Z-X)/np.sqrt(2)
    operator=np.kron(Z,B+D)+np.kron(X,B-D)
    dot=sum(np.kron(a,a) for a in (X,Y,Z))
    results={}
    for key,group in json.loads(LOG.read_text())['sizes'].items():
        n=int(key)
        rows=[]
        for sample in [*group['draws'],group['structured'],group['uniform']]:
            C=sample['correlation_numerators']
            w=sample['denominator']
            links=[]
            for i,j in combinations(range(n),2):
                v=C[i][j]
                assert -w<=v and 3*v<=w
                rho=(np.eye(4)+(v/w)*dot)/4
                dephased=np.diag(np.diag(rho))
                value=abs(np.trace(rho@operator))
                close(value,2*np.sqrt(2)*abs(v)/w)
                close(abs(np.trace(dephased@operator)),np.sqrt(2)*abs(v)/w)
                if 2*v*v>w*w:
                    assert value>2 and [i,j] in sample['edges']
                    links.append([i,j])
                else:
                    assert value<=2+1e-12
            for i,j,k in combinations(range(n),3):
                assert C[i][j]+C[i][k]+C[j][k]>=-w
            assert len({v for link in links for v in link})==2*len(links)
            rows.append(dict(mode=sample['mode'],seed=sample['seed'],links=links))
        print(n,'draws with violation',sum(bool(r['links']) for r in rows[:-2]),
              'violating pairs',sum(len(r['links']) for r in rows[:-2]))
        results[key]=rows
    # Independent matrix witness for the three-site lower bound.
    terms=[sum(np.kron(np.kron(op[0],op[1]),op[2]) for op in ((a,a,I),(a,I,a),(I,a,a)))
           for a in (X,Y,Z)]
    close(np.linalg.eigvalsh(sum(terms)),[-3]*4+[3]*4)
    return dict(states_sha256=hashlib.sha256(LOG.read_bytes()).hexdigest(),sizes=results)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--verify'],['--record'])
    doc=json.dumps(audit(),sort_keys=True,separators=(',',':'))+'\n'
    if sys.argv[1:]==['--record']:
        with OUT.open('x') as f:
            f.write(doc)
    assert OUT.read_text()==doc
