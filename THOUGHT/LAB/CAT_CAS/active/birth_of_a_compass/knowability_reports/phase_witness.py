"""Reapply the four logged interventions on the actual V4 CPU module.

FRAME: readout
OFF-FRAME: retrospective numerical audit of archived CatOS precision interventions
CARRIER: software_orbit
REPRO: bash phase_slabs.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether a discovered probe gives a coordinate of a shared decision region
BRANCH_STATUS: OPEN
OFF_MOONSHOT: model access for an external audit, no new controller or installed changes
"""
from copy import deepcopy
import torch
from phase_certificate import load
from audit_recast import Verify


@torch.no_grad()
def main():
    assert __debug__
    c,_ = next((c,d) for c,d in load() if c['seed']==279102)
    env = Verify(c)
    m = deepcopy(env.b)
    z = c['issued']
    ids = [int(z['outcomes'][method]['paid'][index],16)
           for method,index in [('learn',42),('learn',52),('cold',62),('shuffle',62)]]
    assert ids[0]^ids[1]==ids[2]^ids[3]==1<<146
    assert not (ids[0]>>146)&1 and not (ids[2]>>146)&1
    rows = c['visible']['rows']
    w = torch.tensor(env.w[[j for j,i,_ in rows]],dtype=torch.float64)/65536
    h = torch.stack([torch.from_numpy(a+(b-a)*(i/2**30))
                     for j,i,_ in rows for a,b in [env.h[j]]])
    ref = env.a.step_forward(w,h)
    assert torch.equal(env.a.step_inverse(ref,h),w)
    for x,expected in zip(ids,[[19],[],[],[26]],strict=True):
        # Populate a fresh state in tensor order without the original overlay code.
        pos = 0
        for k,v in m.state_dict().items():
            mask = env.a.state_dict()[k]!=env.b.state_dict()[k]
            n = int(mask.sum())
            original = env.a.state_dict()[k][mask]
            deployed = env.b.state_dict()[k][mask]
            take = torch.tensor([bool(x>>(pos+j)&1) for j in range(n)],dtype=torch.bool)
            v[mask] = torch.where(take,original,deployed)
            if pos<=146<pos+n:
                assert k=='shear_net.2.weight' and mask[4,1] and int(mask.flatten()[:49].sum())==146-pos
            pos += n
        assert pos==217
        out = m.step_forward(w,h)
        assert torch.equal(m.step_inverse(out,h),w)
        wrong = (out!=ref).any(1).nonzero().flatten().tolist()
        assert wrong==expected and z['responses'][hex(x)]==sum(1<<i for i in wrong)
        print(x.bit_count(),'entries | weight',m.shear_net[2].weight[4,1].item(),
              '| failed rows',wrong,'| output tick errors',((out-ref)[wrong]*65536).long().tolist())


if __name__=='__main__':
    main()
