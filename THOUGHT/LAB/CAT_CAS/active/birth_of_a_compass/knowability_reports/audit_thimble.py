"""Independent row-space, physical replay and cross-family checks.

FRAME: readout
OFF-FRAME: exact rational recovery of mixed vector measurements
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_thimble.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize a reusable measurement update by replaying partial histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical sensor and software decoders, no hardware claim
"""
import json
from fractions import Fraction as F
from itertools import permutations
from resource import getrusage, RUSAGE_SELF
import subprocess
import sys
from time import process_time, monotonic

from sympy import ZZ
from sympy.polys.matrices import DomainMatrix

from audit_graft import ROOT, digest, pack, envelope, transition, open_record, seal
from geometry import move
from vernier import issue, restore
from thimble import learn, execute, identity

REV = '29a9c83d5b6c29ffb1350f8b9a2cb27789983824'
PIN = '9b4253bf3f6cc7b43ffe0ea4706700b1dc29b4cc188ac1d68a47285b9aca2fda'
KIND = 'compass.thimble.v1'
DIRECT = (3, (1, -1), (1, 0, 0), (-1, -1, 1))


def acquire():
    proof = open_record((ROOT/'vernier.holo').read_bytes(),
                        '98a0be6c4a51887222a8550fb037c1b9805f0137b8b7fc15a9cd724863da7da9',
                        'compass.vernier.v1')
    memory = [[1, 0], [0, 1]]
    live = [(0, 1)]
    history = []
    for _ in range(3):
        commands = issue(proof['full']['rule'], restore(history), 1)
        raw, stamp = move(pack([(9*u > 16*v)-(9*u < 16*v) for u, v in commands]))
        signs = json.loads(raw)
        assert stamp['restored'] and 0 not in signs
        history.append(dict(commands=commands, signs=signs))
        memory.extend([sign*u, -sign*v] for (u, v), sign in zip(commands, signs, strict=True))
        a, b, c, d = restore(history)
        live.append((memory.index([b, -a]), memory.index([-d, c])))
    return history, memory, live


def obstruction(memory):
    failures = []
    for i, j in permutations(range(len(memory)), 2):
        (a, b), (c, d) = memory[i], memory[j]
        det = a*d-b*c
        assert det
        missing = [col for col, pair in enumerate(((d, -b), (-c, a)))
                   if any(x % det for x in pair)]
        if missing:
            failures.append([i, j, det, missing])
    return failures


def transfer_panel(root, suffix):
    files = []
    tree = subprocess.check_output(['git', 'ls-tree', '-rlz', REV, '--', root], cwd=ROOT.parents[3])
    for line in tree.split(b'\0'):
        if not line:
            continue
        header, path = line.split(b'\t', 1)
        _, kind, oid, length = header.split()
        if (kind == b'blob' and path.endswith(suffix) and b'birth_of_a_compass' not in path.split(b'/')
                and int(length) >= 256):
            files.append((digest(b'thimble/'+path), path, oid))
    seen = set()
    for _, name, oid in sorted(files):
        if oid in seen:
            continue
        seen.add(oid)
        raw = subprocess.check_output(['git', 'cat-file', 'blob', oid], cwd=ROOT)
        for n in (3, 7, 11, 16):
            rows = [[x-128 for x in raw[i*n:(i+1)*n]] for i in range(n)]
            for i, row in enumerate(rows):
                row[i] += 1+sum(map(abs, row))
                if root == 'CAT_CAS/active':
                    k = (i+1) % n
                    row[i], row[k] = row[k], row[i]
            if root == 'FORMULA':
                rows = rows[1:]+rows[:1]
            for deficient in (False, True):
                info = dict(path=name.decode(), oid=oid.decode(), order=n, deficient=deficient)
                yield info, ([rows[-1]]+rows[1:] if deficient else rows), None
        if len(seen) == 8:
            break
    assert len(seen) == 8


def carillon():
    stored = open_record((ROOT/'carillon.holo').read_bytes(),
                         '1a0a604f5c9484cc95ff4ca3477ddf24890e12a851abbba96334544c1f375634',
                         'compass.carillon.v1')
    for group in stored['panels'].values():
        for device in group:
            total = 0
            for p, part in enumerate(device['designs']):
                rows = [[a*b for a in device['calibration'][i] for b in launch]
                        for i, launch in zip(part['ids'], part['launches'], strict=True)]
                wanted = [[F(x, part['scale']) for x in col] for col in zip(*part['coeff'], strict=True)]
                total += len(wanted)
                yield dict(seed=device['seed'], piece=p), rows, wanted
            assert total == 8


def check(rows, program):
    result, coeffs, events, peak = execute(program, rows, trace=True)
    basis = identity(len(rows[0]))
    units = [i for i, e in enumerate(basis) if e in result]
    # Verify every final register, even if it was never claimed as a wire.
    for output, weights in zip(result, coeffs, strict=True):
        assert all(sum(w*x for w, x in zip(weights, inputs, strict=True)) == y
                   for y, inputs in zip(output, zip(*rows, strict=True), strict=True))
    return dict(units=units, peak=peak, actions=events,
                coefficients=digest(pack([[str(x) for x in r] for r in coeffs]))), result, coeffs


def audit(rows, wanted, payload):
    mat = DomainMatrix.from_list(rows, ZZ)
    reduced, den, pivots = mat.rref_den(method='FF')
    oracle = [i for i, line in zip(pivots, reduced.to_list())
              if sum(x != 0 for x in line) == 1]
    assert den
    record = dict(oracle=oracle, rank=len(pivots), inputs=digest(pack(rows)))
    for arm, program in [('direct', DIRECT), ('full', payload['full']['winner']),
                         ('short', payload['short']['winner'])]:
        if program is None:
            continue
        log, output, coeffs = check(rows, program)
        log['exact'] = log['units'] == oracle
        if arm == 'direct':
            assert log['exact']
        if wanted is not None:
            units = identity(len(rows[0]))
            log['stored'] = [target in output and coeffs[output.index(target)] == weights
                             for target, weights in zip(units[:len(wanted)], wanted, strict=True)]
            assert set(range(len(wanted))).issubset(oracle)
            for i, weights in enumerate(wanted):
                assert [sum(x*y for x, y in zip(weights, column, strict=True))
                        for column in zip(*rows, strict=True)] == units[i]
        record[arm] = log
    return record


def main(mode):
    assert __debug__ and mode in ('record', 'check')
    assert digest((ROOT/'THIMBLE_TEST.md').read_bytes()) == PIN
    cpu, wall = process_time(), monotonic()
    history, memory, live = acquire()
    report = dict(plan=PIN, history=history, memory=memory, live=live)
    for limited, tag in [(False, 'full'), (True, 'short')]:
        for divided, suffix in [(True, ''), (False, '_integer')]:
            study = learn(memory, live, limited, divided)
            report[tag+suffix] = study
            print(tag+suffix, study['winner'], study['survivors'], study['proposed'],
                  [e['selection'] for e in study['corrections']], flush=True)
    report['impossible'] = obstruction(memory)
    payload = json.loads(pack(report))
    packet = envelope(KIND, payload, [transition({}, payload, 'project', 0)], 'freeze before transfer')
    seal('thimble.holo', packet, mode == 'record')
    frozen = open_record(packet, digest(packet), KIND)
    assert frozen == payload
    print('setup', process_time()-cpu, 'integer failures', len(report['impossible']), flush=True)
    ledger = dict(program=digest(packet), panels={})
    for label, source in [('prior', carillon()), ('text', transfer_panel('FORMULA', b'.md')),
                          ('source', transfer_panel('CAT_CAS/active', b'.py'))]:
        logs = []
        for info, rows, wanted in source:
            if process_time()-cpu >= 300:
                ledger['timeout'] = True
                break
            result = audit(rows, wanted, frozen)
            logs.append({**info, **result})
        ledger['panels'][label] = logs
        print(label, len(logs), [sum(q.get(arm, {}).get('exact', False) for q in logs)
                                 for arm in ('direct', 'full', 'short')], flush=True)
    seal('thimble_ledger.json', pack(ledger)+b'\n', mode == 'record')
    print('CPU', process_time()-cpu, 'wall', monotonic()-wall,
          'peak KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
