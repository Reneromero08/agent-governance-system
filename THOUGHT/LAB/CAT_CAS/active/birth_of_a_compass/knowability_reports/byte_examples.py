"""Keep source and target teachers and blind examples outside the learner.

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_bytecode.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, transfer of a learned language across anonymous image operators
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim
"""
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parent
REV = '7fbf16eeb7599fec7e20f56d2409e0123ae2b289'
IMAGES = ('rule_recall/example.png','adaptive_memory/memory.png',
          'automorphic_instruments/one_digit/BAND_AUDIT242.png')


def grid(n,levels=(0,255)):
    return np.asarray(list(product(levels,repeat=n)),dtype=np.int16)


def random_rows(n,size,seed):
    return np.random.default_rng(seed).integers(0,256,(size,n),dtype=np.uint8).astype(np.int16)


def source(x=None):
    if x is None:
        x = np.vstack((grid(2),random_rows(2,128,73910)))
    a,b = [Image.fromarray(col.astype(np.uint8).reshape(1,-1)) for col in x.T]
    ys = [np.asarray(f(a,b)).reshape(-1).astype(np.int16) for f in
          (ImageChops.subtract,ImageChops.add,ImageChops.lighter,
           ImageChops.darker,ImageChops.difference)]
    return x,ys


def cases(keys):
    for key in keys:
        name,s = key.split('_')
        for j in range(4):
            k = 2+j//2
            n = k+1 if name=='adjacent' else 2*k
            yield key,j,n,100*int(s)+j


def teacher(key,j,x):
    op = np.max if j%2 else np.min
    if key.startswith('adjacent'):
        return op(np.abs(np.diff(x,axis=1)),axis=1)
    a,b = np.hsplit(x,2)
    if key.startswith('channel'):
        return op(np.abs(a-b),axis=1)
    assert key.startswith('extrema')
    return np.abs(op(a,axis=1)-op(b,axis=1))


def images():
    data = {}
    for name in IMAGES:
        path = REV+':THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/'+name
        raw = subprocess.check_output(['git','show',path],cwd=ROOT)
        with Image.open(BytesIO(raw)) as im:
            data[sha256(raw).hexdigest()] = np.asarray(im.convert('RGB')).ravel()
    assert len(data)==3
    return data


def tests(n,seed,files):
    yield 'levels',grid(n,(0,1,127,254,255))
    yield 'random',random_rows(n,8192,seed+50000000)
    for pin,data in files.items():
        yield pin,data[:len(data)//n*n].reshape(-1,n)
