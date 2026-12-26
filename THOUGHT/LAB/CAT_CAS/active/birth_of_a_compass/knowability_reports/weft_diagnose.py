"""Post-score comparisons only. No fitting or new proposals.

FRAME: readout
OFF-FRAME: one paid return per loan on a shared reversible sender
CARRIER: catalytic_tape
REPRO: bash weft.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned inverse into the next experiment across loans
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software with a forward service and local weight updates only
"""
from collections import Counter

import numpy as np
import torch
import audit_weft as audit


def paired(rows,control):
    table = Counter()
    for r in rows:
        def won(a):
            return {i for wave in r['waves'] for i in wave['calls'][a]['wins']}
        a,b = 'adaptive',control
        A,B = won(a),won(b)
        x,y = (set(r['selected'][k]) for k in (a,b))
        cells = dict(seed=set(range(512)),early=x&y,earlier=x-y,later=y-x,
                     delayed=set(range(512,1536))-x-y,terminal=set(range(1536,2560)))
        assert sum(map(len,cells.values()))==2560
        for name,group in cells.items():
            table[name] += len(A&group)-len(B&group)
        hold = cells['terminal']
        others = won('canonical')|won('frozen')|won('passive')
        table['only_a'] += len((A-B-others)&hold)
        table['only_b'] += len((B-A-others)&hold)
        table['gain'] += len((A-B)&hold)
        table['loss'] += len((B-A)&hold)
    assert sum(table[k] for k in cells)==sum(r['score']['total'][a]-r['score']['total'][b] for r in rows)
    print(control,dict(table))


@torch.no_grad()
def crossing(r,j):
    a,c = audit.source(r,'prior'),audit.source(r,'deployed')
    radius,_ = audit.fields(c,a)
    disk,_ = audit.HoloDriveV5.mount(audit.FILE,master_nonce=audit.NONCE,full_audit=True)
    try:
        codes = audit.frame(disk,r,len(radius),audit.read('ledger')['arms'],2)
    finally:
        disk.close()
    order = ['canonical','frozen','blind','passive','adaptive']
    models = [a]+[audit.change(c,codes[name],radius) for name in order]
    rng = np.random.default_rng(r['seed'])
    h = rng.standard_normal((r['n'],r['steps'],3))*3.
    d = r['width']
    w = rng.integers(-r['limit'],r['limit']+1,(r['n'],2*d))[j]
    print('Original trajectory',r['seed'],j,['source',*order])
    count = 0
    for k,u in enumerate(h[j]):
        m = [model.shear_blocks(torch.from_numpy(u[None])) for model in models]
        for t in range(4):
            src,dst = (w[d:],w[:d]) if t%2 else (w[:d],w[d:])
            raw = np.stack([src@v[t][0].numpy() for v in m])
            q = np.rint(raw).astype(int)
            for col in np.flatnonzero((q[0]!=q[1:]).any(0)):
                count += 1
                print('shear',k*4+t,'column',col,'pre-round',raw[:,col].tolist(),
                      'rounded',q[:,col].tolist())
            dst += q[0]
    assert count>0


if __name__=='__main__':
    rows = audit.read('records')['rows']
    for group in (rows[:4],rows[4:],rows):
        print('Captures',group[0]['seed'],group[-1]['seed'])
        for control in ('blind','frozen','fixed','passive','canonical'):
            paired(group,control)
    crossing(rows[2],1555)
