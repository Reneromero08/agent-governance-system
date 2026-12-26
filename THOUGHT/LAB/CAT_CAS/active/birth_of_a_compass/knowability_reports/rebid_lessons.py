"""Separate replay of spent questions from learning and packet transfer.

FRAME: readout
OFF-FRAME: reallocate paid returns after a reversible sender update
CARRIER: catalytic_tape
REPRO: bash rebid.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use a reply archive to invent and transfer a choice of experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline development and fresh native CPU weight corrections, no installed changes
"""
import numpy as np
import torch

import audit_weft as retired
import rebid as alg
import weft as wt
from weft import cap,tape
from recoup_bank import HERE,check,sha,channel
from _lib.evidence.compass import move

PARENT = {'weft_records.json':'4224f8cf98e773eef8a6747a17f44e7740cc7226c4cc7e1634ed0922a3d59efa',
          'weft_ledger.json':'88c3c39bc811fd703ff5c0ac0dee465fca853eb5fe640f2370b04fd19502b332',
          'weft.holo':'11b2377cfcb39bb36146318bc14ca5b065e981f4520082f5a223adcdd0455726'}


@torch.no_grad()
def paid(r,disk,names):
    # Judge side only. The retired author regenerates previously sealed replies.
    c,a = retired.source(r,'deployed'),retired.source(r,'prior')
    d,n = r['width'],r['n']
    rng = np.random.default_rng(r['seed'])
    h = tuple(torch.from_numpy(rng.standard_normal((n,r['steps'],3))*3).unbind(1))
    orig = torch.from_numpy(rng.integers(-r['limit'],r['limit']+1,(n,2*d))).double()/65536
    x = tape.native(a,h,orig)
    check(tape.fingerprint(x)==r['endpoint'],'retired input')
    ids = np.setdiff1d(np.arange(512,n),r['selected']['canonical'])
    check(len(ids)==1792 and np.array_equal(ids[-1024:],np.arange(1536,2560)),'retired dispatch')
    sub = wt.subset(h,ids)
    q = cap.restore(c,sub,x[ids])
    seal = r['waves'][2]['calls']['canonical']
    check(tape.fingerprint(q)==seal['q'] and sha(ids.astype('<i8').tobytes())==seal['ids'],
          'unpaid question')
    y = tape.native(a,sub,q)
    check(tape.fingerprint(y)==seal['reply'],'retired receipt')
    success = alg.equal(y,x[ids])
    check(ids[success].tolist()==seal['wins'],'retired wins')
    programs = [retired.frame(disk,r,len(wt.zero(c)),names,k)['adaptive'] for k in (1,2)]
    models = [c]+[wt.model(c,p) for p in programs]
    return models,wt.subset(sub,slice(-1024,None)),y[-1024:],q[-1024:],success[-1024:]


def decode(raw,expected,key):
    check(len(raw)==1024 and sha(raw)==expected,'damaged frame')
    a,b = [channel.make_j_frame(key+j) for j in (0,1)]
    data = np.frombuffer(raw,'<f8').reshape(4,32)@(a.T@b)@b.T
    check(np.max(np.abs(data-np.rint(data)))<.01,'unstable program')
    return np.rint(data).astype('<i8').astype('<u4').tobytes()


def transport(store,key,name,raw):
    check(len(raw)==512,'payload size')
    data = np.frombuffer(raw,'<u4').reshape(4,32)
    a = channel.make_j_frame(key)
    wire = channel.cap_j_vector(torch.from_numpy(data.astype(float)@a)).numpy().astype('<f8').tobytes()
    payload,loan = move(wire)
    got = store.slot('program'+name,payload)
    packet = decode(got,sha(wire),key)
    check(packet==raw,'packet mismatch')
    try:
        decode(bytes([got[0]^1])+got[1:],sha(wire),key)
    except RuntimeError:
        return packet,dict(key=key,wire=sha(wire),body=sha(raw),loan=loan)
    raise AssertionError('corrupt packet accepted')


@torch.no_grad()
def learn(store):
    check(all(sha((HERE/k).read_bytes())==v for k,v in PARENT.items()),'changed parent')
    rows = retired.read('records')['rows']
    names = retired.read('ledger')['arms']
    check([r['seed'] for r in rows]==list(range(219096,227096,1000)),'past capture manifest')
    disk,_ = retired.HoloDriveV5.mount(retired.FILE,master_nonce=retired.NONCE,full_audit=True)
    lessons,summary = [],[]
    try:
        for r in rows:
            obs = paid(r,disk,names)
            examples = alg.practice(*obs)
            lessons.append(examples)
            summary.append(dict(seed=r['seed'],cases=len(examples[1]),hits=int(examples[1].sum()),
                            success=int(examples[2].sum()),past_failures=int((~obs[-1]).sum()),
                            digests=[sha(x.tobytes()) for x in examples]))
    finally:
        disk.close()
    x,y,success,shuffled = [np.concatenate(arrays) for arrays in zip(*lessons,strict=True)]
    versions,hist = alg.invent(x,y)
    clean,hclean = alg.invent(x[success],y[success])
    fake,hfake = alg.invent(x,shuffled)
    raw = dict(expand=versions[-1],linear=versions[0],success=clean[-1],shuffle=fake[-1])
    programs,packets = {},{}
    for i,k in enumerate(alg.PROGRAMS):
        programs[k],packets[k] = transport(store,300097+i*10,k,raw[k])
    for k,group in (('expand',versions),('success',clean),('shuffle',fake)):
        check(len(group)==5,'fit cap')
        store.slot('lineage'+k,b''.join(group))
    return programs,dict(pairs=summary,transport=packets,
                          history=dict(expand=hist,success=hclean,shuffle=hfake),
                          columns=alg.NAMES,prior=PARENT,replayed=len(rows)*1792)
