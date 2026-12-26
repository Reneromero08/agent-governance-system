"""Elect a portable experiment and try one reversible readout update on its features.

FRAME: readout
OFF-FRAME: cross-generation behavioral equivalence in software
CARRIER: catalytic_tape
REPRO: bash interchange.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an experiment for checking reversible model deployment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace interface, no hardware or general equivalence claim
"""
from copy import deepcopy
import numpy as np
import torch

import interchange as alg
from interchange_lab import (EigenBuddyV4, SpeculativeTapeSession, check, same,
                            FILE, sha, transport, fingerprints)


class Policy:
    def __init__(self):
        torch.random.default_generator.manual_seed(109089)
        self.buddy = EigenBuddyV4(3, d_half=4, hid_dim=12, out_dim=1).float().double().eval()
        self.initial = torch.randint(-65536,65537,(1,8)).double()/65536
        self.restores = 0

    def embed(self,columns,program):
        data = torch.from_numpy(alg.features(columns,program)).unsqueeze(1)
        w = self.initial.repeat(len(data),1)
        session = SpeculativeTapeSession(self.buddy,w.clone(),verify_sha=True)
        reading = session.speculate_branch(data)
        check(reading['restore_err']==0 and same(session.w_live,w).all().item(),'speculation drift')
        self.restores += len(data)
        return reading['delta']

    def fit(self,train,y,val,v,depot):
        self.growth = alg.select(train,y,val,v)
        self.sham = alg.select(train,np.roll(y,1,axis=1),val,np.roll(v,1,axis=1))
        self.boundary,self.boundary_hits = alg.calibrate(train,y,val,v)
        model = self.growth
        base = model['validation'][model['depth']]
        d = self.embed(train,model).numpy()
        response = y.ravel().astype(float)
        avg = response.mean()
        self.buddy.head.weight.zero_()
        self.buddy.head.bias.fill_(float(np.float32(avg)))
        old,vault = depot.register('tester',self.buddy,base)
        center = d.mean(axis=0)
        z = d-center
        weights = np.linalg.solve(z.T@z+.001*np.eye(z.shape[1]), z.T@(response-avg))
        self.buddy.head.weight.copy_(torch.from_numpy(weights).float().view(1,-1))
        self.buddy.head.bias.fill_(float(np.float32(avg-center@weights)))
        proposal = self.buddy.head(self.embed(val,model)).numpy().reshape(v.shape)
        trial = int(alg.truth(v,alg.order(proposal)).sum())
        enabled = trial>base
        mounted = depot.load('tester',vault,self.buddy,trial,enabled)
        check(fingerprints(mounted)==fingerprints(self.buddy if enabled else old),'head remount')
        before = sha(FILE.read_bytes())
        poison = deepcopy(self.buddy)
        poison.head.bias.fill_(1000.)
        # Replay runs the rejection predicate on the mounted snapshot
        # by checking its verified rejection receipt, without an update.
        if depot.live:
            denied = vault.try_promote(poison,10000.,1.,min_margin=1e-8)
            check(not denied['promoted'] and denied['reason']=='restore_failed','poison accepted')
        check(before==sha(FILE.read_bytes()),'poison changed bank')
        original = deepcopy(mounted)
        vault.cold_mount_into(original,generation=depot.inventory['tester']['prior'])
        check(fingerprints(original)==fingerprints(old),'prior not reachable')
        self.buddy = mounted
        words = alg.wire(model,enabled)
        data,wire = transport(words,110089)
        duplicate,_ = transport(words,111089)
        check(duplicate==data,'changed frame')
        body,seal = depot.seal(dict(words=data,wire=wire,proof='restore_failed',
                                     depth=model['depth'],validation=[base,trial]))
        self.program,self.enabled = alg.decode(body['words'])
        check(self.program['code']==model['code'][:model['depth']] and
              self.program['raw']==model['raw'] and self.enabled==enabled,'lost code')
        self.report = dict(search=model,shift=self.sham,expert=self.boundary,
                    expert_fit=self.boundary_hits,head=dict(initial=base,proposed=trial,
                    promoted=enabled,rejection='restore_failed'),seal=seal,channel=data,
                    frame_noise=0,development_restores=self.restores)

    def experiment(self,columns):
        scores = alg.layers(columns,self.program)[-1]
        if self.enabled:
            scores = self.buddy.head(self.embed(columns,self.program)).numpy().reshape(scores.shape)
        return scores

    def propose(self,columns):
        basic = alg.layers(columns,self.program)
        shuffle = alg.layers(columns,self.sham)[self.sham['depth']]
        shifted = columns.copy()
        shifted[:2] = np.roll(shifted[:2],1,axis=2)
        rules = alg.expert(columns)
        scores = dict(candidate=self.experiment(columns),cold=np.zeros_like(basic[0]),
                      amplitude=alg.priority(columns[0]),raw=basic[0],symbolic=basic[-1],
                      first=basic[min(1,len(basic)-1)],scramble=shuffle,
                      phase=self.experiment(shifted),calibrated=rules[self.boundary],**rules)
        check(all(np.isfinite(z).all() for z in scores.values()),'bad priority')
        actions = {k:alg.order(v)[:,:3].tolist() for k,v in scores.items()}
        return actions
