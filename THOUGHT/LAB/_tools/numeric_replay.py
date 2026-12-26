"""Compare pinned historical numeric helpers on CPU without importing their experiment drivers."""
from __future__ import annotations

import ast
from collections import Counter
from hashlib import sha256
import io
import statistics
from types import SimpleNamespace

from _lib import numerics, verification
from _lib.env_paths import lab_root
from _lib.experiments import checked_bytes, inputs
from _refactor.local_paths import local_path

LAB = lab_root()
INDEX = "_tools/numeric_sources.sha256"
PIN = "bb4b4b50eca50181d8e132280806c2f32e66bd3d2cc4d634883c05995532d3c1"
EXPECTED = Counter(_sample_q16=10, _sample_q16_f64=3, _sample_q16_real=1, _sample_q16_dirty_tape_real=1,
                   gf2_rank=3, f2_rank=5, gf2_det_np=2, gpu_det_bitsliced=4, popc64=4,
                   weights_bytes_and_sha256=4, _bench_median_iqr_ms=1)


def sources():
    index = checked_bytes(local_path(LAB, INDEX), PIN).decode()
    pins = {p: digest for digest, p in (s.split("  ", 1) for s in index.splitlines())}
    if len(pins) != 31:
        raise ValueError("Unexpected numeric source set")
    return inputs(LAB, pins)


def functions(data):
    """Only the reviewed leaf definitions. Resolve the one imported scale from its pinned sibling."""
    found = []
    for path, raw in data.items():
        tree = ast.parse(raw, filename=path)
        constants = {n.targets[0].id: n.value for n in tree.body if isinstance(n, ast.Assign)
                     and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
        if path.endswith("/triton_sl4_v49.py"):
            if ast.literal_eval(constants["Q16_SCALE"]) != 65536.0:
                raise ValueError("Q16_SCALE drift")
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or node.name not in EXPECTED:
                continue
            if node.name.startswith("_sample_q16") and not path.endswith("/commutator_sl4_v49.py"):
                if ast.literal_eval(constants["Q16"]) != 65536.0:
                    raise ValueError("Q16 drift")
            found.append((path, node))
    if Counter(fn.name for _, fn in found) != EXPECTED:
        raise ValueError("Incomplete numeric helper coverage")
    return found


def leaf(path, node, **bindings):
    if node.decorator_list or node.name not in EXPECTED:
        raise ValueError("Expected an undecorated numeric helper")
    env = {"__name__": "_reviewed_helper", **bindings}
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), env)
    return env[node.name]


def samples(fn, name):
    import numpy as np
    import torch

    for scale in (0.0, 4.0, 1 / 65536):
        a, b = (np.random.default_rng(1621) for _ in range(2))
        args = () if name.endswith("_real") else ("cpu",)
        old = fn(11, 5, a, *args, scale=scale)
        new = numerics.sample_q16(11, 5, b, "cpu", scale=scale)
        if (old.dtype != torch.float64 or new.dtype != old.dtype or old.shape != new.shape
                or old.numpy().tobytes() != new.numpy().tobytes() or a.bytes(32) != b.bytes(32)):
            raise ValueError("Q16 output or generator state changed")


def binary_matrices():
    """All 512 square 3x3 cases, including the high bit in every 64-matrix word."""
    import numpy as np

    return ((np.arange(512)[:, None] >> np.arange(9)) & 1).reshape(512, 3, 3)


def words(bits):
    import numpy as np
    import torch

    packed = np.packbits(bits, bitorder="little").view("<i8")
    return torch.tensor(packed.tolist(), dtype=torch.int64, device="cpu")


def fake_clock(times):
    stream = iter(times)
    event = SimpleNamespace(record=lambda: None, elapsed_time=lambda other: next(stream))
    return SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda device: None, Event=lambda **kw: event))


def verify():
    verification.require_checks()
    import hashlib
    import numpy as np
    import torch

    data = sources()
    helpers = functions(data)
    cases = binary_matrices()
    ranks = [numerics.gf2_rank(case) for case in cases]
    dets = [numerics.gf2_det(case) for case in cases]
    packed = [[words(cases[:, i, j]) for j in range(3)] for i in range(3)]
    expected = words(dets)
    if not torch.equal(numerics.det_bitsliced(packed), expected):
        raise ValueError("Packed and dense determinants differ")
    model = torch.nn.Module()
    model.register_buffer("fixed", torch.arange(12, dtype=torch.float64, device="cpu").reshape(3, 4).T)
    times = [9.75, 1.2345, 4.75, 5.0, 3.5, 10.0]
    triton_bodies = set()
    for path, node in helpers:
        name = node.name
        if name == "popc64":
            triton_bodies.add(ast.dump(node, include_attributes=False))
            continue
        backend = torch
        if name == "gpu_det_bitsliced":
            # The sole allocation asks for CUDA. Supply host words, never a CUDA device.
            backend = SimpleNamespace(int64=torch.int64, full=lambda shape, fill, dtype, device:
                                      torch.full(shape, fill, dtype=dtype, device="cpu"))
        if name == "_bench_median_iqr_ms":
            backend = fake_clock(times)
        fn = leaf(path, node, np=np, torch=backend, Q16=65536.0, Q16_SCALE=65536.0,
                  io=io, hashlib=hashlib, statistics=statistics)
        if name.startswith("_sample_q16"):
            samples(fn, name)
            continue
        if name == "weights_bytes_and_sha256":
            ok = fn(model) == numerics.weights_bytes_and_sha256(model)
        elif name == "gpu_det_bitsliced":
            ok = torch.equal(fn(packed, 3), expected)
        elif name == "_bench_median_iqr_ms":
            ok = fn(lambda: None, "cpu", warmup=0, repeats=len(times)) == numerics.timing_summary_ms(times)
        else:
            reference = dets if name == "gf2_det_np" else ranks
            ok = all(fn(case.tolist() if name == "f2_rank" else case) == value
                     for case, value in zip(cases, reference, strict=True))
        if not ok:
            raise ValueError(f"Numeric comparison failed: {path}:{node.lineno} {name}")
    if len(triton_bodies) != 1:
        raise ValueError("Diverging Triton popcount definitions")
    if data != sources():
        raise ValueError("Source drift during replay")
    return Counter(node.name for _, node in helpers)


if __name__ == "__main__":
    result = verify()
    print(f"{result.total()} helpers | 30 CPU comparisons | 4 packed CPU simulations | "
          "4 Triton definitions compared statically | synthetic timings, no GPU run")
