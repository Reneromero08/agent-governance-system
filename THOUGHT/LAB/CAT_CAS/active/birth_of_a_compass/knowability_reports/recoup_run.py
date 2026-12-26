"""One sealed trial with real code lengths, transported questions and actual cold-mount decoding.

FRAME: readout
OFF-FRAME: exact loan return across a CatOS model change
CARRIER: catalytic_tape
REPRO: bash recoup.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a learned failure measurement into a portable recovery experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace and coding interface, no hardware or space bound
"""
import time
START = time.monotonic()
import sys
from pathlib import Path
import struct
import resource
import json

import numpy as np
import torch

import recoup_bank as bank
from recoup_bank import HERE,LAB,sha,check,encode,previous
import recoup_lab as lab
import recoup_code
import recoup

PLAN = LAB/'_research/gates/compass-counterfactual/090.plan.json'
TRIAL = 'recoup-090-once'
PANELS = {'euler-recovery-114090':[114090,115090],
          'analytic-recovery-116090':[116090,117090]}
LEARNED = ('candidate','cold','rotated')
FIXED = recoup.CUTS+recoup.MARGINS+('precision','raw','zraw','zdelta')
FRAME = 118090


def seals():
    paths = [PLAN,HERE/'RECOUP_TEST.md',HERE/'Recoup.lean',HERE/'kinetic_bank.py',
             HERE/'interchange.py',HERE/'interchange_lab.py',previous.FILE,
             *(Path(m.__file__) for m in (previous.core,previous.bridge,previous.storage,
                                           previous.quant,previous.channel)),
             *(HERE/('recoup'+suffix) for suffix in ('.sh','.py','_run.py','_bank.py','_lab.py','_code.py'))]
    return {str(p.resolve().relative_to(LAB)):sha(p.read_bytes()) for p in paths}


def path(key):
    return HERE/('recoup_'+key+'.json')


def freeze(mode,key,data):
    raw = encode(data)+b'\n'
    dest = path(key)
    if mode=='score':
        with dest.open('xb') as f:
            f.write(raw)
    check(dest.read_bytes()==raw,'changed '+key)
    return sha(raw)


def fixed(k):
    if k in recoup.CUTS:
        return dict(cut=k,tree=[],words=[])
    if k in recoup.MARGINS:
        return dict(cut='shear',fixed=k)
    return None


def learn(archive):
    cert = previous.certify_lean_source((HERE/'Recoup.lean').read_text())
    check(cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output)
    words = bank.inherited()
    train,a,_ = lab.load(archive,112090)
    valid,b,_ = lab.load(archive,113090)
    hist = dict(development=[a,b],proof=[cert.certificate_sha256,cert.compiler_output],search={})
    frames = {}
    for name in LEARNED:
        chosen,log = recoup.compile_policy(train,valid,[] if name=='cold' else words,name=='rotated')
        raw = bank.send(chosen,FRAME)
        check(bank.receive(bank.send(chosen,FRAME+2),FRAME+2)==chosen,'frame drift')
        frame = archive.slot(name,raw)
        recovered = bank.receive(frame,FRAME)
        check(recovered==chosen,'code drift')
        frames[name] = frame
        hist['search'][name] = dict(program=chosen,trace=log,frame=sha(frame))
        print(name,chosen['cut'],len(chosen['tree']),[row['bytes'] for row in log],flush=True)
    return frames,hist


def envelope(tag,records):
    return tag+b''.join(struct.pack('<I',len(x))+x for x in records)


def open_packet(packet,learned):
    if learned:
        policy = bank.receive(packet[:256],FRAME)
        k,offset = 'deployed',256
    else:
        k,offset = FIXED[packet[0]],1
        policy = fixed(k)
    bodies = []
    for _ in range(2):
        n, = struct.unpack_from('<I',packet,offset)
        offset += 4
        bodies.append(packet[offset:offset+n])
        offset += n
    check(offset==len(packet),'record framing')
    return k,policy,bodies


def recipient(packet,learned,public):
    k,p,records = open_packet(packet,learned)
    result = []
    for data,(end,u,b,mode) in zip(records,public,strict=True):
        restored = lab.decode(data,end,u,b,p) if p else lab.direct(k,data,end,u,b,mode)
        result.append(restored)
    return result


def evaluate(name,seeds,archive,frames):
    receivers,truth,info = [],[],[]
    tags = dict(frames)
    tags.update({k:bytes([i]) for i,k in enumerate(FIXED)})
    parts = {k:[] for k in tags}
    for seed in seeds:
        rows,meta,(w,x,u,a,b) = lab.load(archive,seed)
        receivers.append((x,u,b,meta['mode']))
        truth.append(w)
        info.append(meta)
        direct = lab.controls(w,rows['whole'][0][1],a,b)
        for k in parts:
            if k in direct:
                body = direct[k]
            else:
                p = bank.receive(frames[k],FRAME) if k in frames else fixed(k)
                body = recoup.score_data(rows[p['cut']],p)
            parts[k].append(body)
    sizes,hashes,exact = {},{},{}
    for k in tags:
        raw = envelope(tags[k],parts[k])
        packet = archive.slot(name+'-'+k,raw)
        received = recipient(packet,k in LEARNED,receivers)
        errors = sum(int((~previous.same(w,t)).sum()) for w,t in zip(truth,received,strict=True))
        check(errors==0,'bad repair '+k)
        exact[k] = [lab.fingerprint(v) for v in received]
        hashes[k] = sha(packet)
        sizes[k] = len(packet)
    best = min((k for k in sizes if k!='candidate'),key=sizes.get)
    signal = max(0,min(sizes['whole'],sizes['rotated'])-sizes['candidate'])
    divergent = sum(x['divergent'] for x in info)
    return dict(captures=info,bytes=sizes,records={k:list(map(len,v)) for k,v in parts.items()},
                exact=exact,hashes=hashes,best=best,signal=signal,unpaid=divergent,
                noise=sum(x['noise'] for x in info),
                capability=bool(divergent>=64 and bank.receive(frames['candidate'],FRAME)['tree']))


def registry(result,cost):
    rows = {}
    dev = result['history']['development']
    for label,p in result['panels'].items():
        def arm(name):
            learned = name in LEARNED
            prog = result['history']['search'][name]['program'] if learned else {}
            return dict(value=p['bytes'][name],costs={'source tapes':3072*int(learned),
                  'target tapes':2048,'frame bytes':256 if learned else 1,
                  'tree splits':len(prog.get('tree',[])),
                  'peak RSS MiB':cost['peak'],'wall seconds':cost['seconds']})
        rows[label] = dict(candidate=arm('candidate'),baseline=arm(p['best']),
          noise=p['noise']+sum(x['noise'] for x in dev),uncertainty=0,
          signal=p['signal'],valid=p['capability'])
    return dict(plan_sha256=sha(PLAN.read_bytes()),trials=[TRIAL],rows=rows)


@torch.no_grad()
def run(mode):
    check(mode in ('score','replay'),'mode')
    if mode=='score':
        check(not any(path(k).exists() for k in ('ledger','choice','records','cost','gate'))
              and not bank.FILE.exists(),'trial already started')
    lock = dict(trial=TRIAL,seal=seals())
    freeze(mode,'ledger',lock)
    archive = bank.Archive(mode)
    frames,hist = learn(archive)
    code = freeze(mode,'choice',hist)
    print('choices locked before holdouts',code,flush=True)
    panels = {}
    for k,seeds in PANELS.items():
        p = evaluate(k,seeds,archive,frames)
        panels[k] = p
        print(k,p['unpaid'],p['bytes'],p['signal'],p['capability'],flush=True)
    check(seals()==lock['seal'],'sources changed during execution')
    result = dict(history=hist,choice_sha256=code,panels=panels,archive=sha(bank.FILE.read_bytes()))
    freeze(mode,'records',result)
    res = [resource.getrusage(who) for who in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    usage = dict(seconds=round(time.monotonic()-START,4),
                 cpu=round(sum(x.ru_utime+x.ru_stime for x in res),4),
                 peak=round(max(x.ru_maxrss for x in res)/1024,3),bank_bytes=bank.FILE.stat().st_size)
    if mode=='score':
        freeze(mode,'cost',usage)
    freeze(mode,'gate',registry(result,json.loads(path('cost').read_bytes())))
    print(mode,usage)


if __name__=='__main__':
    run(sys.argv[1])
