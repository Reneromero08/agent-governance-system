"""Post-score mathematical witness for amplitude aliasing. No sample from the competition.

FRAME: readout
OFF-FRAME: match native forward predictions after a CatOS precision change
CARRIER: catalytic_tape
REPRO: bash audit_resound.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn how to generate new calibration tapes from deployment errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical V4 software fidelity study, widened calibration range, no installed changes
"""
from itertools import product
import math
import numpy as np
import torch
from recoup_bank import make_block,HERE,previous,check
import recoup_lab as tape

R = 2**33


def author(steps):
    block = make_block('ordinary',4)
    for p in block.parameters():
        p.zero_()
    block.shear_net[0].bias[0] = 1.
    unit = block.shear_net[1](torch.ones(1,dtype=torch.float64)).item()
    for index,z in zip((0,32),steps,strict=True):
        block.shear_net[2].weight[index,0] = math.atanh((.25+z/R)/block.shear_bound)/unit
    return block


def evaluate(m,x):
    h = torch.zeros(len(x),3,dtype=torch.float64)
    h[:,0] = torch.arange(len(x))%13
    w = torch.from_numpy(x).double()/65536.
    y = tape.native(m,(h,)*12,w)
    assert torch.equal(tape.rewind(m,(h,)*12,y),w)
    return tape.tape(y)


@torch.no_grad()
def main():
    assert __debug__
    a,b = author((-1,-1)),author((1,-3))
    assert all(torch.equal(x.float(),y.float()) for x,y in zip(a.parameters(),b.parameters(),strict=True))
    assert any(not torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters(),strict=True))
    for m,p in ((a,(-1,-1)),(b,(1,-3))):
        mats = m.shear_blocks(torch.zeros(1,3,dtype=torch.float64))
        assert sum(torch.count_nonzero(t).item() for t in mats)==2
        for j,z in zip((0,2),p,strict=True):
            assert abs(float(mats[j][0,0,0])-(.25+z/R))<1.e-15
    cube = np.array(list(product((-R,0,R),repeat=8)),dtype='<i8')
    assert np.array_equal(evaluate(a,cube),evaluate(b,cube))
    small = np.zeros((8,8),dtype='<i8')
    small[:,0] = [0,1,2,3,2**20,2**20+1,2**20+2,2**20+3]
    v,w = evaluate(a,small),evaluate(b,small)
    assert (w-v)[:,4].tolist()==[0,0,12,0]*2
    assert np.count_nonzero(w-v)==2
    cert = previous.certify_lean_source((HERE/'ResoundLimits.lean').read_text())
    check(cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output)
    print('Two native builds, same FP32 parameters,',len(cube),'identical large tapes')
    print('small input',small[:,0].tolist(),'output B minus A',(w-v)[:,4].tolist())
    print(cert.status,cert.certificate_sha256)


if __name__=='__main__':
    main()
