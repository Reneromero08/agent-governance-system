"""V5 election, rollback and a single portable frame per policy.

FRAME: readout
OFF-FRAME: recover interrupted native loans after two rejected forward challenges
CARRIER: catalytic_tape
REPRO: bash replant.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use counterfactual failures to expand the set of executable repairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU replay, forward service, bounded integer grammar, no hardware claim
"""
from copy import deepcopy
import numpy as np
import torch
import replant as alg
import backcast_policy as prev
from recoup_bank import check,sha,fingerprints,channel


def encode(ops,base,head):
    # The first three words carry length, election and four 12-bit instructions.
    code = 0
    for i,(a,b,c) in enumerate(ops):
        code |= (a+16*b+256*c)<<(12*i)
    fields = [2*len(ops)+int(bool(head)),code%2**24,code>>24]
    fields += base.view('<u4').tolist()+head
    check(len(fields)<=32,'packet overflow')
    return fields


def decode(wire,seed):
    a,b = channel.make_j_frame(seed),channel.make_j_frame(seed+1)
    values = np.frombuffer(wire,dtype='<f8')@(a.T@b)@b.T
    check(len(wire)==256 and np.abs(np.rint(values)-values).max()<.001,'frame')
    words = np.rint(values).astype(np.int64).tolist()
    code = words[1]+(words[2]<<24)
    ops = [[(code>>(12*i+4*j))&15 for j in range(3)] for i in range(words[0]//2)]
    return ops,np.array(words[3:23],dtype='<u4').view('<f4'),words[23:] if words[0]%2 else []


def hits(guess,truth):
    return int((guess==truth).all(1).sum())


class Policy(prev.Reader):
    def base(self,table):
        return table.data@self.weights[:-1]+self.weights[-1]

    def delta(self,table):
        return self.buddy.head(self.embed(table.order)).numpy().reshape(table.valid.shape)

    def fit(self,ops,train,valid,store,depot,primitive):
        self.ops = ops
        name = 'primitive' if primitive else 'learned'
        seed = 209094+(2 if primitive else 0)
        tr,y = train
        val,t = valid
        a,b = alg.Table(tr,ops),alg.Table(val,ops)
        labels = (a.x==y[:,None,:]).all(2)
        self.weights = alg.ridge(a.data,labels)
        residual = labels-self.base(a)
        base = self.base(b)
        initial = hits(b.pick(base)[0],t)
        head = self.buddy.head
        head.weight.zero_()
        head.bias.zero_()
        old,vault = depot.register(name,self.buddy,initial)
        coeff = alg.ridge(self.embed(a.order).numpy(),residual)
        head.weight.copy_(torch.from_numpy(coeff[:-1][None,:]))
        head.bias.copy_(torch.from_numpy(coeff[-1:]))
        trial = hits(b.pick(base+self.delta(b))[0],t)
        enabled = trial>initial
        mounted = depot.load(name,vault,self.buddy,trial,enabled)
        check(fingerprints(mounted)==fingerprints(self.buddy if enabled else old),'promotion')
        original = deepcopy(mounted)
        vault.cold_mount_into(original,generation=depot.inventory[name]['prior'])
        check(fingerprints(original)==fingerprints(old),'rollback')
        words = encode(ops,self.weights,prev.export(mounted) if enabled else [])
        wire = store.slot('replant-'+name,prev.send(words,seed))
        self.ops,self.weights,headwords = decode(wire,seed)
        self.enabled = bool(headwords)
        check(encode(self.ops,self.weights,headwords)==words and self.enabled==enabled,'packet content')
        self.buddy,self.initial = prev.setup()
        self.buddy.head.weight.zero_()
        self.buddy.head.bias.zero_()
        if enabled:
            params = torch.from_numpy(np.array(headwords,dtype='<u4').view('<f4'))
            self.buddy.head.weight.copy_(params[:8].reshape(1,8))
            self.buddy.head.bias.copy_(params[8:])
        check(fingerprints(self.buddy)==fingerprints(mounted),'cold receipt')
        replay,_ = self.choose(val,name)
        check(hits(replay,t)==max(initial,trial),'decision replay')
        return dict(opcodes=self.ops,words=words,frame_sha=sha(wire),bytes=len(wire),
                    vault=depot.inventory[name],enabled=enabled,selection=[initial,trial],
                    validation_rows=len(t),restores=self.restores)

    def choose(self,raw,key):
        regs = alg.intervene(raw,key)
        t = alg.Table(regs,[] if key=='deleted' else self.ops)
        scores = self.base(t)
        if self.enabled and key!='rollback':
            scores += self.delta(t)
        return t.pick(scores)
