"""Post-score explanation of the shared zero transcript, without any further target calls.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_active_reads.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, choose observations from unresolved program behavior
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
import json
from collections import Counter
import numpy as np

from active_reads import simulate,menu,bits,coverage
from byte_examples import ROOT


def inspect():
    rows = json.loads((ROOT/'active_reads_ledger.json').read_bytes())['trials']
    traces = [r['live']['trace'] for g in rows.values() for r in g]
    assert len({t[1][0] for t in traces})==28
    zeros = [t for t in traces if t[0][1]==0]
    assert len(zeros)==31
    print('first zero, settled',len(zeros),sum(t[-1][2]==1 for t in zeros))
    silent = [t for t in zeros if all(y==0 for _,y,_ in t)]
    assert len(silent)==7 and all(t==silent[0] for t in silent)
    z,_ = simulate(menu())
    for q,_,n in silent[0]:
        for i in ([q,33] if q==115 else [q,8] if q==52 else [q]):
            c = np.bincount(z[:,i])
            print('survivors, index, two-step coverage, bits, zero bucket',
                  len(z),i,coverage(z,z[:,i],c),bits(len(z),c),int(c[0]))
        z = z[z[:,q]==0]
        assert len(z)==n
    assert len(z)==336
    for key,g in rows.items():
        print(key,'paired credits for second-question swap',
              Counter(int(np.sign(r['live']['credit']-r['swap']['credit'])) for r in g))
        print('live by deadline',[sum(r['live']['credit']>=9-i for r in g) for i in range(1,9)])


if __name__=='__main__':
    inspect()
