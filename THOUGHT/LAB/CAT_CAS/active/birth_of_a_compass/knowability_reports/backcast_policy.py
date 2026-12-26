"""Learn on self-generated practice tasks and forward an executable cut selector.

FRAME: readout
OFF-FRAME: certify a proposed return by forwarding it through the original source
CARRIER: catalytic_tape
REPRO: bash backcast.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a failed test into labeled experience and a transferable repair experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software, forward service, local trace access, no hardware or space claim
"""
from copy import deepcopy
import numpy as np
import torch

import backcast as alg
from recoup_bank import previous,check,sha,channel,fingerprints


class Depot(previous.Depot):
    def __init__(self,archive):
        self.live = archive.live
        self.inventory = {}


def setup():
    torch.random.default_generator.manual_seed(191093)
    buddy = previous.EigenBuddyV4(3,d_half=4,hid_dim=12,out_dim=1).float().double().eval()
    initial = torch.randint(-65536,65537,(1,8)).double()/65536
    return buddy,initial


def send(words,seed):
    data,wire = previous.transport(words,seed)
    check(data==words,'packet')
    return bytes.fromhex(wire)


def receive(frame,seed):
    a,b = channel.make_j_frame(seed),channel.make_j_frame(seed+1)
    out = np.frombuffer(frame,'<f8')@(a.T@b)@b.T
    check(len(frame)==256 and np.max(np.abs(out-np.rint(out)))<1.e-3,'cross frame')
    fields = np.rint(out).astype(np.int64).tolist()
    n = 15 if fields[5] else 6
    check(not any(fields[n:]),'unexpected padding')
    return fields[:n]


def export(buddy):
    vals = torch.cat([buddy.head.weight.flatten(),buddy.head.bias])
    return vals.numpy().astype('<f4').view('<u4').tolist()


class Reader:
    def __init__(self):
        self.buddy,self.initial = setup()
        self.restores = 0

    def embed(self,features):
        data = torch.from_numpy(features.reshape(-1,3)).unsqueeze(1)
        w = self.initial.repeat(len(data),1)
        session = previous.SpeculativeTapeSession(self.buddy,w.clone(),verify_sha=True)
        out = session.speculate_branch(data)
        check(out['restore_err']==0 and previous.same(session.w_live,w).all().item(),'rollback')
        self.restores += len(data)
        return out['delta']

    def neural(self,features):
        scores = self.buddy.head(self.embed(features)).numpy().reshape(features.shape[:2])
        check(np.isfinite(scores).all(),'readout')
        return scores.argmax(1)

    def fit(self,train,valid,kind,store,depot):
        x,y = train
        v,t = valid
        if kind=='rotate':
            y,t = np.roll(y,1,axis=0),np.roll(t,1,axis=0)
        op,ids,labels,details = alg.induce(x,y,kind)
        truth = (v.expr(op)==t).all(2)
        ranks = alg.ranks(v,ids)
        base = alg.hit_count(ranks[:,:,0].argmax(1),truth)
        raw = self.embed(alg.ranks(x,ids)).numpy()
        response = labels.ravel().astype(float)
        avg = response.mean()
        head = self.buddy.head
        head.weight.zero_()
        head.bias.fill_(float(np.float32(avg)))
        name = 'selector_'+kind
        old,vault = depot.register(name,self.buddy,base)
        center = raw.mean(0)
        z = raw-center
        weights = np.linalg.solve(z.T@z+.001*np.eye(z.shape[1]),z.T@(response-avg))
        head.weight.copy_(torch.from_numpy(weights).float().view(1,-1))
        head.bias.fill_(float(np.float32(avg-center@weights)))
        trial = alg.hit_count(self.neural(ranks),truth)
        enabled = trial>base
        mounted = depot.load(name,vault,self.buddy,trial,enabled)
        check(fingerprints(mounted)==fingerprints(self.buddy if enabled else old),'election')
        rollback = deepcopy(mounted)
        vault.cold_mount_into(rollback,generation=depot.inventory[name]['prior'])
        check(fingerprints(rollback)==fingerprints(old),'old generation')
        words = op+ids+[int(enabled)]+(export(mounted) if enabled else [])
        seed = 192093+alg.VARIANTS.index(kind)*2
        frame = store.slot('backcast-'+kind,send(words,seed))
        data = receive(frame,seed)
        check(words==data,'receiver mismatch')
        self.op,self.ids,self.enabled = data[:2],data[2:5],bool(data[5])
        # Independent decoder with seed and the single packet only.
        self.buddy,self.initial = setup()
        if self.enabled:
            params = torch.from_numpy(np.array(data[6:],dtype='<u4').view('<f4'))
            self.buddy.head.weight.copy_(params[:8].reshape(1,8))
            self.buddy.head.bias.copy_(params[8:])
            check(fingerprints(self.buddy)==fingerprints(mounted),'head transport')
        return dict(**details,expression=self.op,ids=self.ids,validation=[base,trial],
                    validation_possible=int(truth.any(1).sum()),promoted=self.enabled,
                    vault=depot.inventory[name],packet=sha(frame),bytes=len(frame),
                    restores=self.restores)

    def choose(self,view,rollback=False):
        ranks = alg.ranks(view,self.ids)
        if self.enabled and not rollback:
            return self.neural(ranks)
        return ranks[:,:,0].argmax(1)
