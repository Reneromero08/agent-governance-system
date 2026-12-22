"""Catalog and independent Pillow execution for blind image process calibration.

FRAME: readout
OFF-FRAME: offline image operations and generated experimental inputs
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_reagent.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, recursive experimental access from self-produced inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from itertools import product
from hashlib import sha256

import numpy as np
import PIL
from PIL import Image, ImageChops

NAMES = ('lighter', 'darker', 'difference', 'multiply', 'screen', 'soft_light',
         'hard_light', 'overlay', 'add', 'subtract', 'add_modulo', 'subtract_modulo')
OPS = tuple(getattr(ImageChops, s) for s in NAMES)


def coordinates():
    assert PIL.__version__ == '13.0.0'
    return tuple(Image.fromarray(v) for v in np.indices((256, 256), dtype='uint8'))


def catalog(family):
    a, b = coordinates()
    grids = [np.asarray(op(a, b)) for op in OPS]
    x, y = np.asarray(a), np.asarray(b)
    tables, triples = {}, []
    for i, j, k in product(range(12), repeat=3):
        p = grids[i]
        if family == 'cascade':
            out = grids[k][grids[j][p, y], x]
        else:
            assert family == 'parallel'
            out = grids[k][p, grids[j]]
        raw = out.tobytes()
        if raw not in tables:
            tables[raw] = len(triples)
            triples.append((i, j, k))
    return np.frombuffer(b''.join(tables), dtype=np.uint8).reshape(-1, 65536), triples


def execute(family, triple, a, b):
    first, second, final = [OPS[t] for t in triple]
    if family == 'cascade':
        return final(second(first(a, b), b), a)
    return final(first(a, b), second(a, b))


def direct_check(family, table, triples):
    a, b = coordinates()
    # Check even the programs dropped as aliases against actual composed calls.
    seen = {}
    for triple in product(range(12), repeat=3):
        raw = execute(family, triple, a, b).tobytes()
        signature = sha256(raw).digest()
        if signature not in seen:
            assert triple == triples[len(seen)]
            seen[signature] = len(seen)
        assert table[seen[signature]].tobytes() == raw
    assert len(seen) == len(triples)


def call(family, triple, x, y):
    a, b = (Image.new('L', (1, 1), v) for v in (x, y))
    return execute(family, triple, a, b).getpixel((0, 0))
