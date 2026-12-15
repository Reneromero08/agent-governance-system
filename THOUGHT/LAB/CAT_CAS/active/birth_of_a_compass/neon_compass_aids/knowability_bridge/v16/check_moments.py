"""Test both integer moments before the lossy Q8 diagnostic.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: reject arithmetic changes masked by diagnostic quantization
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: host arithmetic control for two signed maps on the 4096-word guest tape
TAPE-NATIVE LOOP: independently check the Gram reductions used by the restored guest
REPRO: python -B -W error v16/check_moments.py with managed TMPDIR
HARDWARE DEPENDENCY: none
"""

import ctypes as ct
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np

from gram_search import HERE, MODES, h, sha


def function(run, mode, n):
    dest = run/f"gram_{mode}_{n}.so"
    source = r"""
#include <stdint.h>
#include "gram.h"
void moments(const int16_t w[P57_D][P57_D], uint64_t out[2]) {
    V16Moments m = v16_gram(w);
    out[0]=m.trace;
    out[1]=m.squares;
}
"""
    subprocess.run(["gcc", "-std=c11", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra",
                    "-Werror", f"-DP57_D={n}", f"-DV16_GRAM={MODES.index(mode)}",
                    "-I", HERE, "-x", "c", "-", "-o", dest], text=True, input=source, check=True)
    fn = ct.CDLL(str(dest)).moments
    fn.restype = None
    fn.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint64)]
    return fn


def matrices(n):
    if n == 3:
        for flat in itertools.product((-4097, 0, 4095), repeat=9):
            yield np.array(flat, dtype=np.int16).reshape(3, 3)
        return
    rng = np.random.default_rng(0xD57+n)
    for val in (0, -32768, 32767, -1):
        yield np.full((n,n), val, dtype=np.int16)
    for count in sorted({0, 1, n//4, n//4 + 1, n//2, n-1, n}):
        for i in range(24):
            w = rng.integers(-32768, 32768, (n,n), dtype=np.int16)
            for col in range(n):
                w[rng.choice(n, n-count, replace=False), col] = 0
            yield w


def exercise(run):
    tests = {}
    for n in (1, 3, 7, 32, 64):
        funcs = {mode:function(run, mode, n) for mode in MODES[1:]}
        result = (ct.c_uint64*2)()
        digest = hashlib.sha256()
        for count, w in enumerate(matrices(n), 1):
            wide = w.astype(np.int64)
            # At n <= 64 both moments fit in signed 64-bit storage.
            g = (wide.T @ wide)//4096
            expected = [int(g.trace()), int((g*g).sum())]
            for method, fn in funcs.items():
                fn(w.ctypes.data, result)
                if list(result) != expected:
                    raise AssertionError((method, n, count, expected, list(result)))
            digest.update(w.astype("<i2", copy=False).tobytes())
            digest.update(bytes(result))
        tests[n] = dict(count=count, inputs_and_moments_sha256=digest.hexdigest())
    return dict(tests=tests, variants=MODES[1:], comparisons=3*sum(x["count"] for x in tests.values()),
                sources={p.name:sha(p.read_bytes()) for p in [Path(__file__), HERE/"gram.h",
                                                            HERE/"gram_search.py"]})


if __name__ == "__main__":
    root = h.prepare_run()
    print("Moments workspace", root, flush=True)
    record = exercise(root)
    with (root/"moments.json").open("x") as f:
        json.dump(record, f, sort_keys=True, indent=2)
        f.write("\n")
    print("PASS", record["comparisons"])
