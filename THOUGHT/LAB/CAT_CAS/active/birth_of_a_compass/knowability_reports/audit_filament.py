"""Forensic replay of existing programs on training banks. Never open test labels.

FRAME: readout
OFF-FRAME: retrospective measurement bounds on anonymous binary records
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_filament.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test whether aggregate discoveries survive every shallower experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference on fixed training trajectories
"""
from collections import Counter
from itertools import combinations
import sys
from time import monotonic,process_time
from resource import getrusage,RUSAGE_SELF

from audit_latticework import ROOT,KIND,open_record,bank,archive,unpack,np,json,digest,pack,seal
from climb_proof import extract_locked_skeleton,certify_lean_source,verify_repair_preserves_lock
from latticework import terminal,compile_layer
from latticework_proof import PACKET,trajectory
from verify_latticework import certify,walk,count,different
from filament import degrees,faces,inspect,decision

LOCK = 'a3d667378cac2e7fae353e716fb5ef5ae4c91bfbc89d35848d8e24b958454490'
PINS = {
    'FILAMENT_TEST.md':'7c6c4d9eddad2b491355c4d377a3df14223d577fa4dc86e0251b3dac5886c6ea',
    'latticework_ledger.json':'5a52701fad162817bc8b7c6b2df17509b4c126f46a31569dccb65ac06755f20b',
    'latticework_pairs.json':'f1da5b86bade2875bf425002c3e014dfb251ce4b78eb75d498f97de15a2a12ef',
    'latticework.py':'a23c1e0aa2d2174676557355fa31e7ba956cfe42156d17beb18ea0abd12b9513',
    'latticework.holo':PACKET,
}


def formal():
    src = (ROOT/'Filament.lean').read_text()
    locked,key = extract_locked_skeleton(src)
    assert key==LOCK and locked.count('<PROOF_SLOT:')==4
    bad = src.replace('= score b (value p)', '= score a (value p)')
    assert bad!=src and not verify_repair_preserves_lock(locked,bad)[0]
    result = certify_lean_source(src,original_locked_source=locked)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Filament.")==4 and 'sorry' not in result.compiler_output
    print(result.status,result.compiler_output,flush=True)
    return dict(lock=key,source=result.certificate_sha256)


def bypass(x,y,states,answers,record,links):
    rows = []
    extra = states[0]
    for item in links:
        moves = np.array(item['switch'])
        t = item['read']
        indices = moves.ravel()
        alt = y.copy()
        alt[indices] ^= 1
        key = np.arange(len(x))//3854
        for s in states[:t]:
            key = key*16+s
        certify(x,y,alt,moves,key*16+extra,states[:t],extra,answers[:t])
        observed = count(x,alt,states[t])
        assert int((observed!=answers[t]).sum())==item['changed_counts']>0
        layer = compile_layer(observed,'live',t)
        assert layer==item['alternate']
        extra = walk(states[t],x,layer)
        assert different(extra,states[t+1])
        delta = alt-y
        assert not delta.sum() and not (delta@x).any()
        products = x[indices].T@(delta[indices,None]*x[indices])
        active = [[i,j,int(products[i,j])] for i,j in combinations(range(16),2) if products[i,j]]
        # An inspection of a raw coordinate followed by the ordinary marginal
        # table implements the proposed bypass without any original history.
        if active:
            i,j,change = active[0]
            shift = count(x,alt,x[:,i])-count(x,y,x[:,i])
            assert int(shift[:,1,j,1,1].sum())==change
        rows.append(dict(t=t,pairs=active,result=decision(x,y,states[t],record,t,alt,'live')))
    return rows


def report(x,y,arms,links):
    support = faces(x,y)
    panel = {}
    for mode in ('live','pooled'):
        record = arms[mode]
        answers = list(map(unpack,record['log']))
        states = trajectory(x,record['program'])
        for s,h in zip(states,answers,strict=True):
            assert np.array_equal(count(x,y,s),h)
        if mode=='live':
            panel['archived'] = bypass(x,y,states,answers,record,links)
        result = []
        for t in range(1,8):
            pred = np.array(terminal(answers[t+1]))[states[t+1]]
            row,ids = inspect(support[t+1],x,y,states[t],pred)
            if ids is not None:
                alt = y.copy()
                alt[ids] ^= 1
                for i in range(t):
                    assert np.array_equal(count(x,alt,states[i]),answers[i])
                assert not np.array_equal(count(x,alt,states[t]),answers[t])
                d = decision(x,y,states[t],record,t,alt,mode)
                assert row['delta']==d['delta']
                row['result'] = d
            result.append(row)
        panel[mode] = dict(degree=degrees(record['program'],answers),tests=result)
    return panel


def summary(panels):
    log = [r for p in panels for r in p['archived']]
    print('prior',len(log),'pair',sum(bool(r['pairs']) for r in log),
          'strict',sum(r['result']['strict'] for r in log),
          'forced',sum(bool(r['result']['forced']) for r in log))
    for mode in ('live','pooled'):
        field = [p[mode] for p in panels]
        for name in ('total','separating','priced'):
            print(mode,name,[sum(p['tests'][t][name] for p in field) for t in range(7)])
        print('maximal degree',Counter(sum(h['address']==i+1 and h['forecast']==i+1
              for i,h in enumerate(p['degree'])) for p in field))
        for k in ('strict','forced'):
            print(k,[sum(bool(p['tests'][t].get('result',{}).get(k)) for p in field) for t in range(7)])


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = monotonic()
    for name,pin in PINS.items():
        assert digest((ROOT/name).read_bytes())==pin
    data = dict(pins=PINS,formal=formal())
    saved = open_record((ROOT/'latticework.holo').read_bytes(),PACKET,KIND)
    ledger = json.loads((ROOT/'latticework_ledger.json').read_bytes())
    seen = set()
    for k,base,ext in [('latticework-python','EIGEN_HOLO','.py'),('latticework-lean','CAT_CAS','.lean')]:
        panels = []
        for (files,prefixes),programs,entry in zip(archive(base,ext,seen),saved[k],ledger[k],strict=True):
            assert files==programs['files']
            panels.append(report(*bank(prefixes[:4]),programs['arms'],entry['proof']['links']))
        print(k,monotonic()-start,flush=True)
        summary(panels)
        data[k] = panels
    seal('filament_receipt.json',pack(data)+b'\n',mode=='record')
    print('wall',monotonic()-start,'process CPU',process_time(),'RSS KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
