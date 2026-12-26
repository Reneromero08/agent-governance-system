"""Replay one actual buffer-only disagreement and inspect the learned contrast on archived calls.

FRAME: readout
OFF-FRAME: isolate a numerical change on local CatOS model handoff
CARRIER: catalytic_tape
REPRO: bash audit_faultline.sh witness
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn failed invariants into reusable experiment programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software fidelity under a terminal-only test interface, no installed changes
"""
from copy import deepcopy
import json

import numpy as np
import torch
from recoup_bank import HERE,previous,sha,HoloDriveV5,check
from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v4 import ContinuousShearSL4BlockV4

ARCHIVE = HERE/'faultline.holo'
NONCE = b'compass-101-demo'
N = 1 << 30


def open_generation(g=None):
    return HoloDriveV5.mount(ARCHIVE,master_nonce=NONCE,full_audit=True,generation=g)[0]


def checkpoint(s,g):
    d = open_generation(g)
    try:
        sd = d.load_state_dict_numpy('block'+str(s),verify=True,zero_copy=False)
        m = ContinuousShearSL4BlockV4(3,d_half=5,hid_dim=12,use_translation=False,
                    unitary_cayley=True,unitary_mode='analytic_2x2').eval()
        m.load_state_dict({k:torch.from_numpy(v.copy()).double() for k,v in sd.items()})
        return m
    finally:
        d.close()


def example(case):
    s,j = case['seed'],12
    assert s==266101
    row = case['rows'][j]
    t = row['traces']['learn']
    i,k = t['witness']
    assert not t['corner'] and k==0 and t['entry'][:2]==['cayley_q',0]
    rng = np.random.default_rng(7010000+s)
    raw = rng.integers(-2048,2049,(24,10))[j]
    u,v = (rng.standard_normal((24,2,3))*3.)[j]
    w = torch.from_numpy(raw[None,:]).double()/65536.
    a,b = (checkpoint(s,case['bank'][r]) for r in ('prior','deployed'))
    assert 'cayley_q' in dict(a.named_buffers()) and 'cayley_q' not in dict(a.named_parameters())
    one = deepcopy(a)
    one.cayley_q[0,0] = b.cayley_q[0,0]
    assert t['entry'][2:]==[float(m.cayley_q[0,0]) for m in (a,one)]
    assert all(torch.equal(p,q) for p,q in zip(a.parameters(),one.parameters(),strict=True))
    assert sum(int((val!=one.state_dict()[key]).sum()) for key,val in a.state_dict().items())==1
    def context(x):
        return torch.from_numpy((u+(v-u)*(x/N))[None,:])
    def output(m,x):
        h = context(x)
        y = m.step_forward(w,h)
        assert torch.equal(m.step_inverse(y,h),w)
        return (y[0]*65536).long().tolist()
    paid = {(x,y):z for x,y,z in row['terminal']}
    assert all(output(a,x)==output(b,x)==paid[x,0]==paid[x,case['k']] for x in (0,N))
    answer = [output(m,i) for m in (a,one,b)]
    for r,key in zip(answer,(0,1,case['k']),strict=True):
        assert r==paid[i,key] and [i,key] in t['asks']
    assert answer[0]!=answer[1]==answer[2]
    # Diagnose the already paid observation in Q16 tick units.
    def trace(m):
        sides = [x.double() for x in torch.tensor(raw).chunk(2)]
        dots = []
        for step,mat in enumerate(m.shear_blocks(context(i))):
            v = torch.bmm(sides[step%2].reshape(1,1,-1),mat)[0,0]
            dots.append(v)
            sides[1-step%2] += v.round()
        assert torch.cat(sides).long().tolist()==output(m,i)
        return torch.stack(dots)
    l,r = trace(a),trace(one)
    step,col = (l.round()!=r.round()).nonzero()[0].tolist()
    one.cayley_q[0,0] = a.cayley_q[0,0]
    assert output(one,i)==answer[0]
    print('seed, job, index, calls:',s,j,i,len(t['asks']))
    print('input ticks:',raw.tolist(),'context:',context(i)[0].tolist())
    print('only edit:',t['entry'],'first differing shear/column:',step,col,
          'pre-round:',float(l[step,col]),float(r[step,col]))
    print('original:',answer[0],'one scalar and complete deployment:',answer[1])


def microscope(cases):
    # No unobserved actions. These are descriptive checks of archived traces.
    learned,sites,buffers,early,matched = [],set(),set(),0,0
    full = 0
    for c in cases:
        for row in c['rows']:
            traces = row['traces']
            if 'd24' in traces:
                early += len(traces['d24']['asks'])
                matched += int(early<=3456-500 and traces['d24']['witness'] is not None)
            t = traces.get('learn')
            if t is None:
                continue
            assert t==traces['shuffle']==traces['constant']
            assert t['rule']==27 and t['first']==23
            paid = {(i,j):y for i,j,y in row['terminal']}
            assert sum(paid[0,0])!=sum(paid[N,0])
            if t['opening'] is None:
                continue
            x,j = t['witness']
            left,right = paid[x,0],paid[x,c['k']]
            assert sum(left)!=sum(right)
            assert left==paid[x,j] and right==paid[x,j+1]
            full += 1
            learned.append(t['entry'][0])
            sites.add((c['seed'],j))
            if t['entry'][0]=='cayley_q':
                buffers.add((c['seed'],j))
    print(cases[0]['family'],'certificates:',full,'sites:',len(sites),'buffer sites:',len(buffers),
          'buffer certificates:',learned.count('cayley_q'),'fixed d24 at 2956 calls:',matched)


@torch.no_grad()
def main():
    assert __debug__ and sha(ARCHIVE.read_bytes())=='91a144e8a52399e67263fddc7d60fe43b35e5ad3bf49f520546a56905c5f688b'
    disk = open_generation()
    try:
        cases = [json.loads(disk.get_slot('recoup','cases'+str(s))) for s in range(261101,269101,1000)]
        info = json.loads(disk.get_slot('recoup','practice'))
        assert info['programs']['learn']==[27,[0,0,23]]
        print('practice counterexample sums:',[[sum(v) for v in r['triple']] for r in info['lessons']])
    finally:
        disk.close()
    example(cases[5])
    microscope(cases[:4])
    microscope(cases[4:])
    cert = previous.certify_lean_source((HERE/'FaultlineContrast.lean').read_text())
    check(cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output)
    print(cert.status,cert.certificate_sha256)


if __name__=='__main__':
    main()
