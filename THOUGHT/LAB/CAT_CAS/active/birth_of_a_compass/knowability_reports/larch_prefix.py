"""Forensic reconstruction of a stopped run. No continuation or gate scores.

FRAME: readout
OFF-FRAME: blind transport across phase trajectories from isolated Eigen Buddy token encoders
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error larch_prefix.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn unpredictable residuals into new physical measurements without a stage schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: native fields drive simulated gauge changes, no deployment or semantic accuracy claim
"""
from pathlib import Path
from time import process_time, monotonic
import json
import sys

import numpy as np
import torch

from audit_larch import (BITS, PLAN, PIN, PROGRAMS, SOURCES, ROOT, MODES,
                         digest, pack, fresh, trace, setup, monitor, grade,
                         envelope, transition, seal, open_record, real)
from audit_heron import encode, response, T

KIND = 'compass.larch.prefix.v1'
COUNTS = (16,16,15)
HASH = '62c9857d7acd605c302324adfd183a9120604522455f193b01db05583cbdb447'
RAW = '84ee0e5252a96497c332592314153d3e854ff93849015757a3d88974c9fb1228'


class Interrupted(Exception):
    pass


def recover():
    buf = BITS.read_bytes()
    assert digest(buf) == HASH and digest(buf[:165131]) == RAW
    rows = iter(map(json.loads, buf.splitlines()))
    streams, commands = [], []
    for s,n in enumerate(COUNTS):
        policies = fresh([.017*(5+s)])
        seed = 85100+s
        frames = []
        for t in range(n):
            arms = {}
            for m in MODES:
                row = next(rows)
                assert (row['seed'],row['t'],row['mode']) == (seed,t,m)
                it = iter(row['bits'])
                item,log = trace(policies[m],lambda js,w: next(it)=='1',True)
                assert item['sha256']==row['sha256'] and next(it,None) is None
                assert item['n']==len(row['bits'])
                arms[m] = item
                commands.append((log, list(policies[m].bank) if m=='live' else []))
            frames.append(dict(arms=arms))
        streams.append(dict(seed=seed,frames=frames))
    last = next(rows)
    assert last['interrupted'] and next(rows,None) is None
    assert (last['seed'],last['t'],last['mode'],len(last['bits'])) == (85102,15,'live',21)
    tail = []
    def replay(js,w):
        if len(tail)==21:
            tail.append((js,w,None))
            raise Interrupted
        bit = last['bits'][len(tail)]=='1'
        tail.append((js,w,bit))
        return bit
    try:
        trace(policies['live'],replay)
        raise AssertionError('unexpected termination')
    except Interrupted:
        assert len(tail)==22
    pending = dict(js=tail[-1][0],w=encode(tail[-1][1]))
    return dict(plan=PIN,journal=HASH,streams=streams,pending=pending),commands,tail


def guard(st,target,theta,js,w):
    assert len(js)==len(set(js))==len(w) and abs(np.linalg.norm(w)-1)<1e-12
    local = np.zeros(32, dtype=complex)
    local[js] = w
    donor = st.source[0]
    patch = torch.from_numpy(local)*donor/donor.abs().square()
    row = st.p[0].clone()
    before = st.project(target[:1])[0,0].item()
    try:
        st.p[0].add_(real(patch))
        change = st.project(target[:1])[0,0].item()-before
    finally:
        st.p[0].copy_(row)
    check = response(theta,js,w)
    info = dict(native_margin=change-T,analytic_margin=check-T,difference=abs(change-check))
    print(info,flush=True)
    assert not (abs(change-check)<1e-11 and abs(change-T)>1e-11 and abs(check-T)>1e-11)
    return info


def replay(frozen,commands,tail,clock,fp,record):
    it = iter(commands)
    bits = 0
    def save(obj):
        row = pack(obj)+b'\n'
        if record:
            assert fp.write(row)==len(row)
        else:
            assert fp.readline()==row
    for s,stream in enumerate(frozen['streams']):
        st,seed,angles,_ = setup('larch-single-85100',s)
        assert seed == stream['seed'] and len(stream['frames'])==COUNTS[s]
        policies = fresh([])
        for t,frame in enumerate(stream['frames']):
            clock()
            with st.rotated(angles[t]) as (target,gap):
                query = monitor(st,target,angles[t])
                for m in MODES:
                    log,bank = next(it)
                    if m=='live':
                        live = log
                        policies['live'].bank = bank
                    for _,js,w,expected in log:
                        assert query(js,w)==expected
                        bits += 1
            result = grade(st,seed,t,angles[t],frame,live,policies)
            assert st.stamp()==st.hash
            save(dict(seed=seed,t=t,stamp=st.hash,gap=gap,**result))
        print(seed,bits,flush=True)
    assert next(it,None) is None and seed==85102
    with st.rotated(angles[15]) as (target,gap):
        query = monitor(st,target,angles[15])
        for js,w,expected in tail[:-1]:
            assert query(js,w)==expected
        js,w,y = tail[-1]
        assert y is None and frozen['pending']==dict(js=js,w=encode(w))
        detail = guard(st,target,angles[15],js,w)
    assert st.stamp()==st.hash
    save(dict(seed=seed,t=15,interrupted=True,guard=detail,complete_bits=bits,partial_bits=21))
    if not record:
        assert fp.read()==b''


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('recover','grade','check')
    start,wall = process_time(),monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert digest(PLAN.read_bytes())==PIN
    for module,pin in SOURCES.items():
        assert digest(Path(module.__file__).read_bytes())==pin
    local = {'larch.py':'965a04d1d5ef75377bb72d704dec02fe092b9cc1ec3983365a9e3fc301044b5a',
             'audit_larch.py':'811adc9482ca27c15ab110023207853d8fa97c8831a318fc85675890decc9234'}
    for name,pin in {**PROGRAMS,**local}.items():
        assert digest((ROOT/name).read_bytes())==pin
    def clock():
        assert process_time()-start<1200
    payload,commands,tail = recover()
    raw = envelope(KIND,payload,[transition({},payload,'recover',0)],'before late patch grading')
    seal('larch_prefix.holo',raw,mode=='recover')
    frozen = open_record(raw,digest(raw),KIND)
    clock()
    if mode!='recover':
        record = mode=='grade'
        path = ROOT/'larch_prefix_test.jsonl'
        with path.open('xb' if record else 'rb',buffering=0 if record else -1) as fp:
            replay(frozen,commands,tail,clock,fp,record)
        print(digest(path.read_bytes()))
    clock()
    print('cpu',process_time()-start,'elapsed',monotonic()-wall)


if __name__=='__main__':
    main(sys.argv[1])
