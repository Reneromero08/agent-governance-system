"""Post-score check of changed requests, without reading the answers to those requests.

FRAME: readout
OFF-FRAME: predict which CatOS histories warrant paid reinterpretation
CARRIER: catalytic_tape
REPRO: bash reopen.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned experiment for retracting prior beliefs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded CPU service and locally simulated teachers, no deployed change
"""
import json
from hashlib import sha256
import sys

import numpy as np
import torch
import audit_reopen as audit
from audit_reopen import HOME,FILE,NONCE,HoloDriveV5,run,digest,parent,model,weight,read


def public_inputs(row):
    # Judge reconstructs the public target before comparison. Only its checksum
    # and the target itself matter. Never look at wins, replies or path truth.
    h,w = audit.sample(row)
    x = run(model(row,'prior'),h,w,False)
    assert digest(x)==row['endpoint']
    return tuple(t[1280:] for t in h),x[1280:]


def compare(row,disk):
    seed = row['seed']
    def seal(key,index):
        buf = disk.get_slot('recoup',key)
        assert sha256(buf).hexdigest()==row['seals'][index]
        return json.loads(buf)
    h,x = public_inputs(row)
    c = model(row,'deployed')
    radius,_ = parent.fields(c,c)
    program = seal('schedule'+str(seed),1)['programs']
    wave = seal(f'wave{seed}_1',2)
    def propose(k):
        p = np.zeros(len(radius),'<i2')
        for step in [row['initial'],*row['logs'][k]]:
            if not step['accepted']:
                break
            p = weight(disk,seed,step['frame'],len(radius))
        assert program[k]==digest(p)
        m = parent.change(c,p,radius)
        q = run(m,h,x,True)
        assert digest(q)==wave[k]['proposal'] and wave[k]['ids']==list(range(1280,2304))
        return q
    candidate = propose('learn')
    others = {}
    for k in ('twice','full','unlimited'):
        alternative = propose(k)
        ids = np.flatnonzero((candidate!=alternative).any(1))
        assert bool(len(ids))==(wave[k]['proposal']!=wave['learn']['proposal'])
        item = dict(changed=len(ids))
        if len(ids):
            i = ids[0]
            item.update(first=int(i+1280),candidate=candidate[i].tolist(),other=alternative[i].tolist())
        others[k] = item
    return dict(seed=seed,comparison=others)


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record','verify')
    rows = read('records')['rows']
    disk,_ = HoloDriveV5.mount(FILE,master_nonce=NONCE,full_audit=True)
    try:
        outputs = [compare(row,disk) for row in rows]
    finally:
        disk.close()
    target = HOME/'reopen_public.json'
    packet = audit.compact(outputs)+b'\n'
    if mode=='record':
        with target.open('xb') as f:
            f.write(packet)
    assert packet==target.read_bytes()
    for item in outputs:
        print(item['seed'],{k:v['changed'] for k,v in item['comparison'].items()})


if __name__=='__main__':
    main(sys.argv[1])
