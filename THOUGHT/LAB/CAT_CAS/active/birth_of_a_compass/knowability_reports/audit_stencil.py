"""Seal and audit simultaneous anonymous measurements.

FRAME: readout
OFF-FRAME: one-bit measurement design for unknown equality partitions
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_stencil.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, reuse discoveries to measure before the task is known
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software measurement on archived fragments
"""
import json
from resource import getrusage,RUSAGE_SELF,RUSAGE_CHILDREN
from statistics import stdev
import subprocess
import sys
from time import monotonic,process_time

from stencil import ROOT,PLAN,PIN,digest,pack,open_record,seal,transition,envelope
from stencil_programs import RULES,program,MODES,verify_short
from stencil_bound import bounds,knockout
from geometry import move

LAB = ROOT.parents[3]
REV = '9280ea90ad074530da2c4232ec9b9ee3aa371f06'
KIND = 'compass.stencil.deploy.v1'


def archives(ext,seen):
    tree = subprocess.check_output(['git','ls-tree','-rz',REV,'--','CAT_CAS/active'],cwd=LAB)
    files = {}
    for item in tree.split(b'\0'):
        if item.endswith(ext) and not item.endswith(b'/AGENTS.md'):
            header,p = item.split(b'\t',1)
            files[p] = header.split()[-1]
    cases = []
    with subprocess.Popen(['git','cat-file','--batch'],cwd=LAB,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        for p in sorted(files,key=lambda p:(digest(b'stencil/'+p),p)):
            proc.stdin.write(files[p]+b'\n')
            proc.stdin.flush()
            blob,kind,n = proc.stdout.readline().split()
            assert blob==files[p] and kind==b'blob'
            data = proc.stdout.read(int(n))[8192:8448]
            assert proc.stdout.read(1)==b'\n'
            key = digest(data)
            if len(data)!=256 or key in seen:
                continue
            seen.add(key)
            cases.append(([p.decode(),blob.decode(),key],data))
            if len(cases)==16:
                break
        proc.stdin.close()
        assert proc.wait()==0
    assert len(cases)==16
    return cases


def design(mode,classes):
    base = len(classes)
    reps = list(dict.fromkeys(classes))
    batch = []
    for d in range(16):
        refs = reps+list(range(base,base+d))
        qs = [tuple(refs[j] for j in row) for row in program(mode,len(reps),d)]
        batch.append(qs)
    return batch


def observe(raw,start,batch):
    bits = []
    for d,qs in enumerate(batch):
        for q in qs:
            assert 1<=len(q)<=3 and len(set(q))==len(q) and all(0<=j<start+d for j in q)
            # Charge all wires regardless of early positive matches.
            bits.append(int(sum(raw[j]==raw[start+d] for j in q)>0))
    x = sum(v<<j for j,v in enumerate(bits))
    answer,stamp = move(x.to_bytes((len(bits)+7)//8,'little'))
    assert stamp['restored']
    return answer


def infer(classes,batch,answer):
    payload = int.from_bytes(answer,'little')
    for qs in batch:
        signature = {}
        for i,q in enumerate(qs):
            for j in q:
                c = classes[j]
                signature[c] = signature.get(c,0)|(1<<i)
        assert len(signature)==len(set(classes))
        lookup = {v:k for k,v in signature.items()}
        assert len(lookup)==len(signature) and 0 not in lookup
        lookup[0] = len(classes)
        classes.append(lookup[payload&((1<<len(qs))-1)])
        payload >>= len(qs)
    assert not payload


def run(mode,raw):
    transcript = []
    classes = []
    for start in range(0,256,16):
        batch = design(mode,classes)
        code = pack(batch)
        answer = observe(raw,start,batch)
        transcript.append([digest(code),len(code),answer.hex()])
        infer(classes,batch,answer)
    return dict(log=transcript,classes=classes)


def audit(mode,raw,result):
    # Reinstall from the record only. Decode independently using all
    # possible previous classes, without seeing the truth until the end.
    known = []
    queries = []
    prefix = [0]
    for i,(pin,volume,answer) in enumerate(result['log']):
        program.cache_clear()
        batch = design(mode,known)
        assert digest(pack(batch))==pin and len(pack(batch))==volume
        intact = bytes.fromhex(answer)
        assert observe(bytes((151*x+47)%256 for x in raw),16*i,batch)==intact
        pos = 0
        for qs in batch:
            code = [intact[t//8]>>(t%8)&1 for t in range(pos,pos+len(qs))]
            fits = set(known)|{len(known)}
            for r,bit in zip(qs,code,strict=True):
                classes = {known[j] for j in r}
                if bit:
                    fits &= classes
                else:
                    fits -= classes
            assert len(fits)==1
            known.append(fits.pop())
            prefix.append(len(set(known)))
            queries.append(qs)
            pos += len(qs)
        assert (pos+7)//8==len(intact)
    assert len(known)==256 and result['classes']==known
    assert all((known[i]==known[j])==(raw[i]==raw[j]) for i in range(256) for j in range(i))
    costs = list(map(len,queries))
    stats = dict(bits=sum(costs),wires=sum(len(q) for qs in queries for q in qs),
                 mask_bytes=sum(p[1] for p in result['log']),
                 reply_bytes=sum(len(p[2])//2 for p in result['log']))
    if mode=='learned':
        stats['classes'] = prefix[16::16]
        stats['counts'] = costs
        stats['bounds'] = bounds(prefix,costs)
        stats['witnesses'] = [knockout(known,queries,p) for p in range(0,241,16)]
        assert stats['witnesses'][0] is not None
    return stats


def score(cases):
    def total(m,field):
        return sum(b[m][field] for b in cases)
    def arm(m):
        return dict(value=total(m,'bits'),costs=dict(banks=16,batches=256,
                   bits=total(m,'bits'),wires=total(m,'wires')))
    best = min(('registered','graph','individual'),key=lambda m:total(m,'bits'))
    delta = [b[best]['bits']-b['learned']['bits'] for b in cases]
    minimum = min(b['learned']['bounds']['any']['minimum'] for b in cases)
    print({m:[total(m,f) for f in ('bits','wires','mask_bytes','reply_bytes')] for m in MODES})
    print('min batches',minimum,'paired 2SE',8*stdev(delta),flush=True)
    return dict(candidate=arm('learned'),baseline=arm(best),signal=minimum,noise=0,
                valid=True,uncertainty=0)


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = monotonic()
    assert verify_short()==27 and digest(PLAN.read_bytes())==PIN
    keys = json.loads(PLAN.read_bytes())['holdouts']
    seen = set()
    banks = {k:archives(e,seen) for k,e in zip(keys,(b'.md',b'.json'),strict=True)}
    payload = dict(rules=RULES)
    timing = dict.fromkeys(MODES,0.)
    for k in keys:
        payload[k] = []
        for tag,raw in banks[k]:
            row = dict(source=tag)
            for m in MODES:
                clock = monotonic()
                row[m] = run(m,raw)
                timing[m] += monotonic()-clock
            payload[k].append(row)
    packet = envelope(KIND,payload,[transition({},payload,'project',0)],'freeze masks before comparison')
    seal('stencil.holo',packet,mode=='record')
    saved = open_record(packet,digest(packet),KIND)
    assert saved==payload
    end = monotonic()
    print('sealed',end-start,timing,flush=True)
    ledger = {}
    scores = {}
    for k in keys:
        ledger[k] = []
        for (tag,raw),fresh in zip(banks[k],saved[k],strict=True):
            assert tag==fresh['source']
            ledger[k].append({m:audit(m,raw,fresh[m]) for m in MODES})
        print(k)
        scores[k] = score(ledger[k])
    seal('stencil_ledger.json',pack(ledger)+b'\n',mode=='record')
    seal('stencil_pairs.json',pack(dict(plan_sha256=PIN,trials=['stencil'],rows=scores))+b'\n',mode=='record')
    kids = getrusage(RUSAGE_CHILDREN)
    print('audit',monotonic()-end,'wall',monotonic()-start,'CPU',
          process_time()+kids.ru_utime+kids.ru_stime,'RSS KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
