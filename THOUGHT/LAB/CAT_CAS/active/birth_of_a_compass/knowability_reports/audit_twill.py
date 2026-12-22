"""Seal anonymous experiments, then recover the true spatial access limits.

FRAME: readout
OFF-FRAME: local communication on archived binary fields
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_twill.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize new local measurements from observed indistinguishability
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated distributed reads
"""
from io import BytesIO
import json
import sys
from resource import getrusage,RUSAGE_CHILDREN,RUSAGE_SELF
from time import monotonic,process_time
from PIL import Image
from audit_graft import ROOT, digest, seal, envelope, open_record, transition, pack
from alloy_data import LAB,git,FAMILIES
from twill import MODES, deploy
from verify_twill import audit,schedules

REV = 'd639f9183b3607d24cc62535157b3a5ddc7ccd29'
PIN = '4e74e4fea68c6a64dfa2209c278dc52e5c3b84c85bc908ba11cc67a1d9c96a23'
PLAN = LAB/'_research/gates/compass-counterfactual/057.plan.json'
KIND = 'compass.twill.v1'


def exclusions():
    seen = set()
    for name in ('assay','alloy'):
        buf = git('show',REV+':./'+str(ROOT.relative_to(LAB))+'/'+name+'.holo')
        h = json.loads(buf)['geometry']['coordinates']
        if name=='assay':
            files = h['practice']+h['assay-optics']['files']+h['assay-prose']['files']
        else:
            files = [item['file'] for group in h.values() for item in group]
        seen.update(f['sha'] for f in files)
    assert len(seen)==120
    return seen


def extract(family,seen):
    base,ext = FAMILIES[family]
    paths = git('ls-tree','-r','-z','--name-only',REV,'--',base).decode().split(chr(0))
    result = []
    for pin,path in sorted((digest(('twill/'+p).encode()),p) for p in paths if p.endswith(ext)):
        raw = git('show',REV+':./'+path)
        if len(raw)<512 or digest(raw) in seen:
            continue
        seen.add(digest(raw))
        start = None
        if family==2:
            with Image.open(BytesIO(raw)) as im:
                white = Image.new('RGBA',im.size,'white')
                image = Image.alpha_composite(white,im.convert('RGBA')).convert('L')
                source = image.resize((16,16),Image.Resampling.BILINEAR).tobytes()
        else:
            start = int(pin,16)%(len(raw)-255)
            source = raw[start:start+256]
        med = sorted(source)[127]
        bits = [int(b>med) for b in source]
        info = dict(path=path,sha=digest(raw),start=start,threshold=med,ones=sum(bits))
        result.append((info,bits))
        if len(result)==24:
            break
    assert len(result)==24
    return result


def run(bits):
    ports = [[(i&240)|((i+1)&15) for i in range(256)],[(i+16)%256 for i in range(256)]]
    logs = {name:deploy(bits,ports,name) for name in MODES}
    reversed_ports = [[255-j for j in reversed(row)] for row in ports]
    flip = deploy(bits[::-1],reversed_ports,'live')
    flip['final'].reverse()
    return dict(logs=logs,noise=int(flip!=logs['live']))


def price(cases,noise):
    costs = dict(tiles=len(cases),rounds=len(cases)*8,bits=len(cases)*8*256)
    totals = {m:sum(c['values'][m][-1] for c in cases) for m in MODES}
    best = min(MODES[1:],key=totals.get)
    signal = sum(c['success'] for c in cases)
    print('best',best,'noise',noise,'signal',signal,'oracle',sum(c['relay'] for c in cases),
          'floor',sum(c['blind'][-1] for c in cases),totals,flush=True)
    return dict(candidate=dict(value=totals['live'],costs=costs),
                baseline=dict(value=totals[best],costs=costs),
                signal=signal,noise=noise,uncertainty=0,valid=noise==0)


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = monotonic()
    plan = PLAN.read_bytes()
    assert digest(plan)==PIN
    keys = json.loads(plan)['holdouts']
    seen = exclusions()
    files,packets = {},dict(plan=PIN)
    for key,family in zip(keys,(0,2),strict=True):
        files[key] = extract(family,seen)
        packets[key] = [dict(file=f,**run(bits)) for f,bits in files[key]]
        print(key,monotonic()-start,flush=True)
    buf = envelope(KIND,packets,[transition({},packets,'project',0)],'seal anonymous addressing')
    seal('twill.holo',buf,mode=='record')
    saved = open_record(buf,digest(buf),KIND)
    assert saved==packets
    programs = schedules()
    print('relay sets',len(programs),flush=True)
    ledger,rows = {},{}
    for key in keys:
        cases = []
        for (f,bits),trial in zip(files[key],saved[key],strict=True):
            assert trial['file']==f
            cases.append(audit(bits,trial['logs'],programs))
        ledger[key] = cases
        rows[key] = price(cases,sum(t['noise'] for t in saved[key]))
    seal('twill_ledger.json',pack(ledger)+b'\n',mode=='record')
    seal('twill_pairs.json',pack(dict(plan_sha256=PIN,trials=['twill'],rows=rows))+b'\n',mode=='record')
    kids = getrusage(RUSAGE_CHILDREN)
    print('wall',monotonic()-start,'CPU',process_time()+kids.ru_utime+kids.ru_stime,
          'RSS KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
