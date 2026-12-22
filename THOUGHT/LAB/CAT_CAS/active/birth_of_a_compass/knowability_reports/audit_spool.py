"""Single blind run with count-only acquisition, sealed decisions and independent checks.

FRAME: readout
OFF-FRAME: exact reconstruction from anonymous counts of linked events
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_spool.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, construct new sensors from disagreement about possible histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software count oracle with a growing observation window
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json
import subprocess
import sys
from time import monotonic, process_time
from resource import getrusage, RUSAGE_SELF
from audit_graft import ROOT, seal, digest, envelope, transition, open_record
from audit_vantage import pack
from spool import recover
from spool_design import alternatives, look
from verify_spool import certify


REV = 'd9b872bb6ac72843af11eba32f6eb8689b2aa028'
LAB = ROOT.parents[3]
PLAN = LAB/'_research/gates/compass-counterfactual/054.plan.json'
PIN = 'eff3a6e1689ce3173b2a6082263fe1537180b18a2b51a8c2828019eea676da11'
MODES = ('live','single','pack','random','collision','entropy','static')
KIND = 'compass.spool.v1'


def git(*args):
    return subprocess.check_output(['git',*args],cwd=LAB)


def source(plan):
    seen = set()
    panels = {}
    for panel,(folder,ext,letters) in zip(plan['holdouts'],[
            ('FORMULA','.py',b' \t\n\r\v\f'),
            ('_refactor/handoffs','.md',b'abcdefghijklmnopqrstuvwxyz')],strict=True):
        paths = git('ls-tree','-rz','--name-only',REV,'--',folder).decode().split('\0')
        ids = sorted((digest(('spool/'+p).encode()),p) for p in paths if p.endswith(ext))
        data = []
        for pin,p in ids:
            raw = git('show',REV+':./'+p)
            if len(raw)<256 or digest(raw) in seen:
                continue
            seen.add(digest(raw))
            off = int(pin[:16],16)%(len(raw)-63)
            seq = ''.join(str(int(x in letters)) for x in raw[off:off+64])
            data.append((dict(path=p,sha256=digest(raw),offset=off),seq))
            if len(data)==16:
                break
        assert len(data)==16
        panels[panel] = data
    return panels


def count_device(bits):
    def run(menu):
        words = set(menu)
        h = len(menu[0])
        return sum((bits+bits)[i:i+h] in words for i in range(len(bits)))
    return run


def cold(log,mode):
    # Neither file paths nor original positions are available during replay.
    released = iter(log)

    def meter(mask):
        terms,_,answer = next(released)
        assert terms==mask
        return answer

    alternatives.cache_clear()
    look.cache_clear()
    replay = recover(64,meter,mode)
    assert next(released,None) is None
    return replay


def collect(inputs):
    data = {}
    for panel, jobs in inputs.items():
        data[panel] = [dict(file=f,results={}) for f,_ in jobs]
        for mode in MODES:
            alternatives.cache_clear()
            look.cache_clear()
            t = process_time()
            for j,(_,bits) in enumerate(jobs):
                data[panel][j]['results'][mode] = recover(64,count_device(bits),mode)
            print(panel,mode,'CPU',round(process_time()-t,4),'search',look.cache_info(),flush=True)
    return data


def score(inputs,records):
    rows = {}
    ledger = {}
    for panel,jobs in inputs.items():
        noise = 0
        report = []
        for (f,bits), row in zip(jobs,records[panel],strict=True):
            assert f==row['file']
            scores = {}
            for mode in MODES:
                result = row['results'][mode]
                scores[mode] = certify(bits,result,mode=='live')
                assert cold(result['log'],mode)==result
            shifted = recover(64,count_device(bits[17:]+bits[:17]),'live')
            noise += int(shifted!=row['results']['live'])
            report.append(scores)
        ledger[panel] = report
        totals = {}
        for m in MODES:
            arms = [r[m] for r in report]
            calls = sum(a['calls'] for a in arms)
            costs = dict(streams=len(arms),calls=calls,max_bits=max(a['max_bits'] for a in arms))
            totals[m] = dict(value=calls,costs=costs)
        best = min(MODES[1:],key=lambda m:totals[m]['value'])
        depths = [s['live']['depth'] for s in report]
        print(panel,depths,best,{m:z['value'] for m,z in totals.items()},flush=True)
        rows[panel] = dict(candidate=totals['live'],baseline=totals[best],
                           signal=sum(d>=3 for d in depths),noise=noise,
                           valid=noise==0,uncertainty=0)
    return ledger,dict(plan_sha256=PIN,trials=['spool'],rows=rows)


def main(mode):
    assert __debug__ and mode in ('record','check','verify')
    start,t0 = monotonic(),process_time()
    assert digest(PLAN.read_bytes())==PIN
    inputs = source(json.loads(PLAN.read_bytes()))
    record = mode=='record'
    if mode=='verify':
        packet = (ROOT/'spool.holo').read_bytes()
    else:
        data = collect(inputs)
        packet = envelope(KIND,data,[transition({},data,'project',0)],'commit blind count programs')
        seal('spool.holo',packet,record)
    data = open_record(packet,digest(packet),KIND)
    t = process_time()
    print('through seal CPU',t-t0,'wall',monotonic()-start,flush=True)
    ledger,pairs = score(inputs,data)
    seal('spool_ledger.json',pack(ledger)+b'\n',record)
    seal('spool_pairs.json',pack(pairs)+b'\n',record)
    print('grading CPU',process_time()-t,'total wall',monotonic()-start,
          'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
