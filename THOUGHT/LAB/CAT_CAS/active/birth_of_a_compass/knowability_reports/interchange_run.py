"""Commit one policy before any receiver observations on the two unseen families.

FRAME: readout
OFF-FRAME: cross-generation behavioral equivalence in software
CARRIER: catalytic_tape
REPRO: bash interchange.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an experiment for checking reversible model deployment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace interface, no hardware or general equivalence claim
"""
import time
START = time.monotonic()
import json
from pathlib import Path
import resource
import sys

import numpy as np
import torch

import interchange_lab as lab
from interchange_lab import HERE, LAB, sha, check, encode
from interchange_policy import Policy
import interchange as alg

PLAN = LAB/'_research/gates/compass-counterfactual/089.plan.json'
DOC = HERE/'INTERCHANGE_TEST.md'
FAMILIES = {'euler-catos-089':(105089,106089),'analytic-catos-089':(107089,108089)}
FIXED = ('cold','amplitude','near','scaled','condition','column')
TRIAL = 'interchange-089-once'


def seal():
    docs = DOC.read_text()
    for module in (lab.core,lab.bridge,lab.storage):
        check(sha(Path(module.__file__).read_bytes()) in docs,'unregistered '+module.__name__)
    files = [PLAN,DOC,HERE/'Interchange.lean',HERE/'kinetic_bank.py',
             *(HERE/('interchange'+suffix) for suffix in ('.sh','.py','_lab.py','_policy.py','_run.py')),
             *(Path(m.__file__) for m in (lab.channel,lab.core,lab.quant,lab.bridge,lab.storage))]
    return {str(p.resolve().relative_to(LAB)):sha(p.read_bytes()) for p in files}


def artifact(name):
    return HERE/('interchange_'+name+'.json')


def persist(mode,name,obj):
    path = artifact(name)
    buf = encode(obj)+b'\n'
    if mode=='score':
        with path.open('xb') as fp:
            fp.write(buf)
    check(buf==path.read_bytes(),'sealed '+name+' mismatch')


def packed(y):
    return np.packbits(y,bitorder='little').tobytes().hex()


def learn(depot):
    proof = lab.certificate()
    a,b = lab.Source(103089,64,'ordinary'),lab.Source(104089,32,'ordinary')
    y,v = a.judge(depot),b.judge(depot)
    policy = Policy()
    policy.fit(a.columns,y,b.columns,v,depot)
    record = dict(proof=proof,source=[a.receipt,b.receipt],outcomes=[packed(y),packed(v)],
                  positive=[int(y.sum()),int(v.sum())],policy=policy.report)
    return policy,record


def propose(policy):
    sources,actions = {},{}
    for name,seeds in FAMILIES.items():
        sources[name] = [lab.Source(i,576,name.split('-')[0]) for i in seeds]
        rows = [policy.propose(s.columns) for s in sources[name]]
        actions[name] = {k:rows[0][k]+rows[1][k] for k in rows[0]}
    return sources,actions


def grade(sources,actions,depot,policy):
    ys = [s.judge(depot) for s in sources]
    y = np.concatenate(ys)
    masks = {k:alg.truth(y,np.asarray(rank)) for k,rank in actions.items()}
    first = {k:int(mask.sum()) for k,mask in masks.items()}
    full = {k:int(alg.truth(y,np.asarray(rank),3 if k in FIXED else 1).sum())
            for k,rank in actions.items()}
    # A deployment without a learned head is exactly its own symbolic
    # procedure. Compare rollback only when this operation actually exists.
    competitors = [k for k in actions if k not in ('candidate','first','symbolic')]
    if policy.enabled:
        competitors.append('symbolic')
    if policy.program['depth']>1 or (policy.enabled and policy.program['depth']>0):
        competitors.append('first')
    top = max(competitors,key=full.get)
    rescue = masks['candidate'] & ~masks['raw'] & ~masks['scramble']
    effect = {}
    for k in actions:
        effect[k] = [int((masks['candidate']&~masks[k]).sum()),
                     int((~masks['candidate']&masks[k]).sum())]
    valid = policy.program['depth']>0 and first['candidate']>=64 and first['candidate']-first['raw']>=24
    groups = [s.receipt for s in sources]
    yhit = masks['candidate']
    return dict(first=first,budget=full,paired=effect,best=top,
                single_best=max(competitors,key=first.get),signal=int(rescue.sum()),
                capability=bool(valid),noise=sum(s['noise'] for s in groups),
                positive=int(y.sum()),possible=int(y.any(axis=1).sum()),
                by_seed=[int(x.sum()) for x in np.split(yhit,2)],
                witnesses=np.flatnonzero(rescue).tolist(),outcomes=packed(y),sources=groups)


def registry(result,cost):
    rows = {}
    h = result['learning']['policy']
    for name,p in result['panels'].items():
        def arm(k):
            paid = k not in FIXED
            programs = h['shift' if k=='scramble' else 'search']['attempts']
            if k in ('raw','calibrated'):
                programs = 6 if k=='raw' else 4
            return dict(value=p['budget'][k],costs={'source replays':2304*int(paid),
                'target replays':1152 if paid else 3456,'total replays':3456,
                'target traces':27648,'candidate expressions':programs if paid else 0,
                'channel bytes':256 if paid and k!='calibrated' else 0,
                'peak RSS MiB':cost['peak'],'wall seconds':cost['seconds']})
        rows[name] = dict(candidate=arm('candidate'),baseline=arm(p['best']),
                          valid=p['capability'],noise=p['noise']+h['frame_noise']+
                          sum(s['noise'] for s in result['learning']['source']),
                          uncertainty=0,signal=p['signal'])
    return dict(plan_sha256=sha(PLAN.read_bytes()),rows=rows,trials=[TRIAL])


@torch.no_grad()
def run(mode):
    check(mode in ('score','replay'),'mode')
    if mode=='score':
        check(not any(artifact(k).exists() for k in ('ledger','choices','records','cost','gate'))
              and not lab.FILE.exists(),'trial consumed')
    persist(mode,'ledger',dict(seal=seal(),trial=TRIAL))
    depot = lab.Depot(mode)
    policy,learning = learn(depot)
    print('source measurements sealed',learning['positive'],policy.program,policy.enabled,flush=True)
    batches,actions = propose(policy)
    public = dict(program=policy.report['seal'],training=sha(encode(learning)),actions=actions)
    persist(mode,'choices',public)
    print('target decisions sealed',sha(encode(public)),flush=True)
    panels = {k:grade(batches[k],actions[k],depot,policy) for k in FAMILIES}
    check(seal()==json.loads(artifact('ledger').read_bytes())['seal'],'changed during run')
    result = dict(learning=learning,panels=panels,bank=depot.inventory,
                  bank_sha256=sha(lab.FILE.read_bytes()),tester_restores=policy.restores,
                  choices_sha256=sha(artifact('choices').read_bytes()))
    persist(mode,'records',result)
    res = [resource.getrusage(i) for i in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    usage = dict(seconds=round(time.monotonic()-START,4),peak=round(max(r.ru_maxrss for r in res)/1024,3),
                 cpu=round(sum(r.ru_utime+r.ru_stime for r in res),4),bank_bytes=lab.FILE.stat().st_size)
    if mode=='score':
        persist(mode,'cost',usage)
    persist(mode,'gate',registry(result,json.loads(artifact('cost').read_bytes())))
    print(mode,usage)
    for name,p in panels.items():
        print(name,p['first'],p['best'],p['budget'][p['best']],p['signal'],p['capability'])


if __name__=='__main__':
    run(sys.argv[1])
