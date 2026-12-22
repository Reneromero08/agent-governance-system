"""Exact full-menu access with an independent primitive-row rival.

FRAME: readout
OFF-FRAME: sign measurements with a bounded analog input
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_vernier.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize a recursive experiment generator from rejected controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact normalized signals in software, no hardware claim
"""
from collections import Counter
from itertools import combinations
from math import gcd
import json
from resource import RUSAGE_SELF, getrusage
import subprocess
import sys
from time import process_time, monotonic

from audit_graft import ROOT, digest, pack, envelope, transition, open_record, seal
from geometry import move
from vernier import rays, veto, induce, caps, issue, restore

REV = '0b80887899d544dbc9df2448b99cbb10629fec35'
PIN = '5051a193589f2f4d6041151880e167d8e063a804773acf0c25f867bc0e84ceff'
KIND = 'compass.vernier.v1'


def panel(root, suffix):
    tree = subprocess.check_output(['git', 'ls-tree', '-rlz', REV, '--', root], cwd=ROOT.parents[3])
    files = []
    for line in tree.split(b'\0'):
        if not line:
            continue
        info, path = line.split(b'\t', 1)
        _, tag, oid, size = info.split()
        if path.endswith(suffix) and tag == b'blob' and int(size):
            files.append((digest(b'vernier/'+path), path, oid))
    seen = set()
    for _, path, oid in sorted(files):
        if oid in seen:
            continue
        seen.add(oid)
        blob = subprocess.check_output(['git', 'cat-file', 'blob', oid], cwd=ROOT)
        x = 1+sum(65 <= c <= 90 for c in blob[:63])
        y = 1+sum(97 <= c <= 122 for c in blob[-63:])
        yield path.decode(), oid.decode(), x, y
        if len(seen) == 64:
            break


def limits(state, g):
    a, b, c, d = state
    area = b*c-a*d
    return g*(c+d)//area, g*(a+b)//area


def transfer(rule):
    mismatches, tested, by_g = [], 0, Counter()
    for left, right in combinations(rays(7), 2):
        for g in (1, 2, 3, 5):
            state = left+right
            tested += 1
            got, expected = caps(rule, state, g), limits(state, g)
            if got != expected:
                by_g[g] += 1
                if len(mismatches) < 3:
                    mismatches.append([state, g, got, expected])
    return dict(tested=tested, wrong=sum(by_g.values()), samples=mismatches,
                wrong_by_gain={str(k): v for k, v in by_g.items()})


def direct(state, g):
    # Parameterize arbitrary primitive rows by threshold v/q.
    a, b, c, d = state
    low, high = a+b, c+d
    found = []
    for q in range(2, 2*g*low*high//(b*c-a*d)+1):
        first = max(q*a//low+1, (q*c+high-1)//high-g)
        last = min((q*c-1)//high, q*a//low+g)
        for v in range(first, last+1):
            if gcd(q, v) == 1:
                found.append((q-v, v))
    return sorted(found)


def interact(rule, g, x, y):
    history, batches = [], []
    state = (0, 1, 1, 0)
    shots = 0
    for _ in range(16):
        a, b, c, d = state
        assert a*y < b*x and c*y > d*x and b*c-a*d == 1
        commands = issue(rule, state, g)
        if not commands or commands != direct(state, g):
            return dict(status='menu failure', batches=batches, state=state, shots=shots)
        assert commands == issue(rule, restore(history), g)
        if shots+len(commands) > 200000:
            return dict(status='shot limit', batches=batches, shots=shots)
        assert all(not veto(state, g, r) for r in commands)
        if batches:
            # An interior threshold now was interior on the parent as well.
            # It would already have cut the cone if it had been allowed.
            assert all(veto(batches[-1]['state'], g, r) for r in commands)
        log = dict(state=state, count=len(commands), menu=digest(pack(commands)))
        # Commit all commands before measuring. Pass only signs through the tape.
        bits = [(u*x > v*y)-(u*x < v*y) for u, v in commands]
        raw, stamp = move(pack(bits))
        assert stamp['restored'] and raw == pack(bits)
        measured = json.loads(raw)
        log['signs'] = digest(raw)
        batches.append(log)
        shots += len(commands)
        history.append(dict(commands=commands, signs=measured))
        if 0 in measured:
            u, v = commands[measured.index(0)]
            assert gcd(u, v) == 1 and u*x == v*y and measured.count(0) == 1
            return dict(status='identified', answer=[v, u], shots=shots, batches=batches)
        # The live update sees only the last menu and its replies.
        left, right = (a, b), (c, d)
        for (u, v), s in zip(commands, measured, strict=True):
            if s > 0 and v*left[1] > u*left[0]:
                left = v, u
            if s < 0 and v*right[1] < u*right[0]:
                right = v, u
        state = left+right
        assert state == restore(history)
    return dict(status='round limit', batches=batches, shots=shots)


def main(mode):
    assert __debug__ and mode in ('record', 'check')
    cpu, wall = process_time(), monotonic()
    assert digest((ROOT/'VERNIER_TEST.md').read_bytes()) == PIN
    payload = json.loads(pack(dict(full=induce(False), short=induce(True), plan=PIN)))
    packet = envelope(KIND, payload, [transition({}, payload, 'project', 0)], 'freeze before archive')
    seal('vernier.holo', packet, mode == 'record')
    data = open_record(packet, digest(packet), KIND)
    assert payload == data
    report = dict(program=digest(packet), panels={}, transfer={})
    for label in ('short', 'full'):
        study = data[label]
        result = transfer(study['rule'])
        report['transfer'][label] = result
        print(label, study['rule'], len(study['errors']), study['survivors'], result)
    for root, suffix, g in [('FORMALGEN', b'.lean', 1), ('EIGEN_HOLO', b'.py', 3)]:
        logs = []
        for path, oid, x, y in panel(root, suffix):
            if process_time()-cpu >= 300:
                report['timeout'] = True
                break
            record = interact(data['full']['rule'], g, x, y)
            logs.append(dict(path=path, oid=oid, x=x, y=y, g=g, **record))
        report['panels'][root] = logs
        print(root, len(logs), Counter(v['status'] for v in logs),
              Counter(len(v['batches']) for v in logs), sum(v['shots'] for v in logs))
    seal('vernier_ledger.json', pack(report)+b'\n', mode == 'record')
    print('CPU', process_time()-cpu, 'wall', monotonic()-wall, 'KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
