"""Replay the 625 frozen questions at the actual rounded amplitudes.

FRAME: readout
OFF-FRAME: deterministic PyTorch verification of the already specified Juniper commands
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_juniper_native.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use learned coordinates to synthesize contradictions in competing history laws
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolated software check, no full training or hardware claim
"""
from collections import Counter
from contextlib import redirect_stdout
from fractions import Fraction as F
from hashlib import sha256
from io import StringIO
import json
from math import sqrt, nextafter, inf
from pathlib import Path
import sys
from time import process_time

import numpy as np
import torch

from audit_hickory import native, Station
from juniper import source, PIN
from juniper_proof import recompile, cover, physical, read

ROOT = Path(__file__).parent
LOG = ROOT/'juniper_native.json'


def digest(blob):
    return sha256(blob).hexdigest()


def prepare(ledger):
    index = {}
    snapped = []
    for path,status,questions in ledger:
        batch = []
        for a,b,i,j,u,v,bit in questions:
            key = i,j,u,v
            if key not in index:
                x = sqrt(float(u))
                while (F(x)**2<u if bit else F(x)**2>u):
                    x = nextafter(x,inf if bit else 0.)
                z = sqrt(float(v))
                g = [0.]*5
                g[i],g[j] = x,-z
                index[key] = g,bit
            g,y = index[key]
            assert y==bit
            batch.append((a,b,i,j,F(g[i])**2,F(g[j])**2,bit))
        snapped.append((path,status,batch))
    assert len(index)==len(set(tuple(g) for g,_ in index.values()))==625
    commands = np.array([g for g,_ in index.values()],dtype=np.float64)
    return snapped,commands,[y for _,y in index.values()]


def analyze(rows,answers,h):
    c,d = source(h)
    targets = Counter()
    mismatches = []
    for num,(row,y) in enumerate(zip(rows,answers,strict=True)):
        i,j = [a for a,g in enumerate(row) if g!=0]
        u,v = F(row[i])**2,F(row[j])**2
        if physical(h,i,j,u,v)!=y:
            mismatches.append(num)
        for direction in (-1,1):
            # Only preceding memory changes. Each isolated U stays fixed.
            first = c[i]*u/(1+d[i]*u)
            other = c[j]*v/(1+(d[i]+F(direction,32))*u+d[j]*v)
            if (other>first)!=bool(y):
                targets[f"{i}/{direction}"] += 1
    return mismatches,dict(targets)


def run():
    start = process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(89650)
    protocol = digest((ROOT/'JUNIPER_NATIVE.md').read_bytes())
    assert protocol=='8ff6c6b384f5bb2259a273d0c19c0adc4bdf2e813dd4ab22cf9e5424a8ed85c6'
    data = read('hickory.holo',PIN)
    ledger,records,d = recompile(data)
    snapped,commands,expected = prepare(ledger)
    control = commands/2
    committed = digest(commands.tobytes()+control.tobytes())
    print("pre-reading gradient sha256",committed,flush=True)
    warm = Station(native(),data['setup'],625)
    y = warm.read(commands)
    sham = warm.read(control)
    assert warm.warm==warm.hash()
    live_errors,exclusions = analyze(commands,y,data['setup'])
    sham_errors,_ = analyze(control,sham,data['setup'])
    changed = [k for k,(a,b) in enumerate(zip(y,sham,strict=True)) if a!=b]
    wrong = [k for k,(a,b) in enumerate(zip(y,expected,strict=True)) if a!=b]
    check = StringIO()
    verified = False
    if not wrong and not live_errors:
        try:
            with redirect_stdout(check):
                cover(snapped,records,d,data['setup'])
            verified = True
        except AssertionError:
            print("rounded cover rejected")
    summary = dict(wrong=wrong,live_errors=live_errors,sham_errors=sham_errors,
                   changed=len(changed),excluded=exclusions,verified=verified,
                   restored=warm.hash()==warm.warm,
                   min_abs_weight=min(map(abs,warm.log[0]['weight'])))
    print(summary)
    print(check.getvalue())
    cpu = process_time()-start
    print("process CPU after imports",round(cpu,4))
    assert cpu<120
    payload = dict(protocol=protocol,command_pin=committed,summary=summary,
                   version=str(torch.__version__),record=warm.journal(),
                   expected=expected,changed=changed,certificate=check.getvalue())
    ok = verified and not sham_errors and bool(changed) and len(exclusions)==6
    return json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n',ok


if __name__=='__main__':
    assert __debug__
    mode, = sys.argv[1:]
    assert mode in ('acquire','check') and LOG.exists()==(mode=='check')
    raw,ok = run()
    if mode=='acquire':
        with LOG.open('x') as file:
            file.write(raw)
    else:
        assert LOG.read_bytes()==raw.encode()
    print(mode,digest(raw.encode()),"pass",ok)
    assert ok
