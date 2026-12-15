"""Anonymous differentiation and read-only oracle for the physical parent.

FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
"""
import numpy as np
from source60 import base,OLD,require
from nineteenth59 import torch,m,w,vector,mask,reopen,locks,jac,watch
from anonymous60 import generators,instrument,point,measure


def parent():
    data,key = base.fetch("reader59")
    earlier,tag = base.base.fetch("reader58")
    require(key==OLD and tag==data["source"],"lineage")
    return data["writer"],earlier["writer"]


def readouts(net,old,ids,grad=False):
    a = jac(net,old) if grad else locks(net,old)
    return torch.cat([a,watch(net,ids,grad)])


def design(net,old,ids,seed):
    rng = np.random.default_rng(seed)
    before = net.export()
    j = readouts(net,old,ids,True).detach().numpy()
    perm = rng.permutation(j.shape[1])
    matrix = j[rng.permutation(len(j))][:,perm]
    x = vector(net)[mask(net)].numpy()[perm]
    groups,rank = generators(x,matrix)
    prompts = w.random_phasors(64,32,seed+123)
    fresh = w.vmap_jacobian_wide(net,prompts).detach()[:,mask(net)].numpy()[:,perm]
    ops = instrument(x,fresh,groups)
    require(before==net.export(),"changed parent")
    return x,perm,prompts,groups,rank,ops,matrix,fresh


def write(net,perm,u):
    theta = vector(net)
    theta[mask(net)] = torch.from_numpy(u[np.argsort(perm)])
    m.write(net,theta)


def interface(snapshot,perm,prompts):
    model = reopen(snapshot)
    selected = mask(model)
    addr = torch.nonzero(selected).flatten()[torch.from_numpy(perm)]
    original = vector(model)
    @torch.no_grad()
    def probe(i,j,v,eps):
        theta = original.clone()
        k = addr[j]
        theta[k] += eps*theta[k]**v
        m.write(model,theta)
        try:
            return float(w.observe_wide_view(model,prompts[i:i+1])[0])
        finally:
            m.write(model,original)
    def verify():
        require(model.export()==snapshot,"temporary mutation")
    return probe,verify


def read(snapshot,perm,prompts,ops,**kwargs):
    oracle,verify = interface(snapshot,perm,prompts)
    decoded,error = measure(ops,oracle,**kwargs)
    verify()
    return decoded,error
