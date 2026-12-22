"""Archive sources and exact trajectory audit. No synthesis receives these matrices.

FRAME: readout
OFF-FRAME: rational vector measurements through calibrated mixtures
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_carillon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn an inferred measurement code into successive new inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software readout on archive-derived matrices
"""
import json
import subprocess
from random import Random
import numpy as np
from audit_graft import ROOT, digest, pack
from geometry import move
from carillon import WIDTH, P

N = 448
BLOCKS = 8
REV = 'dc573c2f207957ef581384578bbef0831051f6ff'
LAB = ROOT.parents[3]


def archive(size):
    tree = subprocess.check_output(['git', 'ls-tree', '-rzl', REV, '--', 'CAT_CAS/active'], cwd=LAB)
    blobs = {}
    for record in tree.split(b'\0'):
        if not record:
            continue
        info, name = record.split(b'\t', 1)
        if (name.endswith((b'.md', b'.py', b'.lean', b'.json')) and not name.endswith(b'/AGENTS.md')
                and info.split()[1] == b'blob' and int(info.split()[3]) > 16384):
            blobs[name] = info.split()[2]
    buf, used = bytearray(), []
    with subprocess.Popen(['git', 'cat-file', '--batch'], cwd=LAB,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for name in sorted(blobs, key=lambda s: (digest(b'carillon/'+s), s)):
            proc.stdin.write(blobs[name]+b'\n')
            proc.stdin.flush()
            sha, tag, length = proc.stdout.readline().split()
            assert sha == blobs[name] and tag == b'blob'
            piece = proc.stdout.read(int(length))[16384:24576][:size-len(buf)]
            assert proc.stdout.read(1) == b'\n'
            used.append([name.decode(), sha.decode(), len(piece)])
            buf.extend(piece)
            if len(buf) == size:
                break
        proc.stdin.close()
        assert proc.wait() == 0
    assert len(buf) == size
    return bytes(buf), used


def gains(k, seed):
    rng = Random(seed)
    rows = []
    for r in range(1, 49):
        t = rng.randint(1, 997)
        if seed == 6600:
            factors = [1, r]
        elif seed % 10 == 0:
            factors = [1]+[rng.randint(1, 997) for _ in range(k-1)]
        else:
            exps = (0, 1, 4, 6) if seed % 10 == 1 else (0, 2, 5, 9)
            factors = [r**d for d in exps[:k]]
        rows.append([t]+factors)
    enc = pack(rows)
    payload, stamp = move(enc)
    assert stamp['restored'] and payload == enc
    return json.loads(payload)


def independent(cols):
    # Full rank of the indicated integer minor modulo P implies full
    # rational rank. A coefficient row of its inverse is a witness.
    a = np.array(cols % P, dtype=np.int64)
    idx = list(range(len(a)))
    pivots = []
    for col in range(a.shape[1]):
        i = len(pivots)
        hits = np.flatnonzero(a[i:, col])
        if not len(hits):
            break
        pos = i+int(hits[0])
        a[[i, pos]] = a[[pos, i]]
        idx[i], idx[pos] = idx[pos], idx[i]
        pivots.append(idx[i])
        row = a[i]*pow(int(a[i, col]), -1, P) % P
        a[i+1:] = (a[i+1:] - a[i+1:, col:col+1]*row) % P
    return pivots


def price_bits(arr):
    return max(abs(x).bit_length() for x in arr.flat)


def transmit(x, images, matrices, calibration, piece):
    launch = np.array(piece['launches'], dtype=object)
    coef = np.array(piece['coeff'], dtype=object)
    ids = piece['ids']
    signals = []
    for r, y in enumerate(images):
        c = np.array([calibration[i][r] for i in ids], dtype=object)
        signals.append((y @ launch.T)*c)
    wanted = signals[0]
    leak = sum(signals[1:])
    commands = x @ launch.T
    combined = wanted+leak
    # A direct command in each batch checks the cached simulator.
    assert np.array_equal(sum((a @ commands[:, 0])*v for a, v in
                              zip(matrices, calibration[ids[0]], strict=True)), combined[:, 0])
    raw = pack(combined.tolist())
    answer, stamp = move(raw)
    assert stamp['restored'] and answer == raw
    recovered = np.array(json.loads(answer), dtype=object) @ coef
    assert np.array_equal(recovered, (wanted-leak) @ coef)
    den = piece['scale']
    assert np.all(recovered % den == 0)
    record = dict(commands=digest(pack(commands.tolist())), replies=digest(raw), size=len(raw),
                  bits_in=price_bits(commands), bits_out=price_bits(combined))
    return recovered//den, record


def simulate(blob, cal, design):
    matrices = (np.frombuffer(blob, dtype=np.uint8).reshape(len(cal[0]), N, N)
                .astype(np.int64)-128).astype(object)
    x = np.eye(N, WIDTH, dtype=object)
    seen, log = [], []
    for _ in range(BLOCKS):
        seen.append(x)
        # Cache the hidden simulator's linear action on this block only.
        # Every paid response is still one mixture on a single vector.
        images = [a @ x for a in matrices]
        start = 0
        next_x, entries = [], []
        for piece in design:
            width = len(piece['coeff'][0])
            sl = slice(start, start+width)
            output, record = transmit(x[:, sl], [a[:, sl] for a in images], matrices, cal, piece)
            entries.append(record)
            next_x.append(output)
            start += width
        x = np.column_stack(next_x)
        assert start == WIDTH and np.array_equal(x, images[0])
        log.append(dict(parts=entries, next=digest(pack(x.tolist()))))
    pivots = independent(np.column_stack(seen))
    # A complete new input block is independent of every preceding
    # command. Retaining all earlier raw readings cannot determine T on it.
    certified = max(0, len(pivots)//WIDTH-1)
    return dict(log=log, pivots=pivots, transitions=certified, archive=digest(blob))
