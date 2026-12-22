"""Archived Lab panels and Boolean predicate meter. Hidden data stay on this side.

FRAME: readout
OFF-FRAME: anonymous aggregate readings of archived image and source data
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_wicker.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning an experimental language by reusing prediction errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from random import Random
import subprocess

import numpy as np
from PIL import Image

LAB = Path(__file__).resolve().parents[4]
REV = '7039288d22042130e047cc0b97758f0de807e2e1'
BASE = 'CAT_CAS/active/birth_of_a_compass/'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=LAB)


def sample(name, j, raw):
    rng = Random((48000 if name == 'ink' else 48100)+j)
    if name == 'source':
        data = raw or bytes(1)
        return [data[i]+256*data[(i+1)%len(data)]
                for i in (rng.randrange(len(data)) for _ in range(512))]
    assert name == 'ink'
    with Image.open(BytesIO(raw)) as im:
        top = im.convert('RGBA')
        white = Image.new('RGBA', top.size, 'white')
        gray = Image.alpha_composite(white, top).convert('L')
        pixels = np.asarray(gray.resize((128, 128), Image.Resampling.BILINEAR))
    words = []
    for p in rng.sample(range(125*125), 512):
        y, x = divmod(p, 125)
        words.append(sum(int(v < 192) << k for k, v in
                         enumerate(pixels[y:y+4, x:x+4].ravel())))
    return words


def blocks(name):
    names = git('ls-tree', '-rz', '--name-only', REV, '--', BASE).decode().split(chr(0))
    if name == 'source':
        paths = [s for s in names if s.endswith('.py') and
                 str(Path(s).parent) == BASE+'knowability_reports']
    else:
        paths = [s for s in names if s.endswith('.png')]
    assert len(paths) >= 16
    for j, path in enumerate(sorted(paths, key=lambda p:sha256(p.encode()).digest())[:16]):
        raw = git('show', REV+':THOUGHT/LAB/'+path)
        words = sample(name, j, raw)
        yield dict(path=path, sha=sha256(raw).hexdigest(),
                   rows=sha256(np.asarray(words, dtype='<u2').tobytes()).hexdigest()), words


def evaluate(program, inputs):
    """Run pointwise wires, including all transforms on which a probe depends."""
    x = np.asarray(inputs, dtype=np.int64)
    bank = [(x >> bit) & 1 for bit in range(16)]
    mask = 0
    for node in program:
        loss, ids, lut = node['gate']
        bit = node['bit']
        assert not (mask >> bit & 1)
        assert all((k < 16 and mask >> k & 1) or 16 <= k < len(bank) for k in ids)
        index = sum((bank[k] << b for b, k in enumerate(ids)), start=np.zeros_like(x))
        prediction = (lut >> index) & 1
        if node['lookup']:
            mapping = dict(node['lookup'])
            prediction = np.array([mapping.get(int(v), default)
                                   for v, default in zip(x & mask, prediction)])
        err = bank[bit] ^ prediction
        bank.append(err)
        yield prediction, err
        mask |= 1 << bit


def machine(words):
    x = np.asarray(words, dtype=np.int64)
    def install(keys, program):
        mask = sum(1 << n['bit'] for n in program[:-1])
        ids = np.searchsorted(keys, x & mask)
        _, flags = list(evaluate(program, x))[-1]
        def read(lo, hi):
            assert 0 <= lo < hi <= len(keys)
            return np.count_nonzero((lo <= ids) & (ids < hi) & flags)
        return read
    return install
