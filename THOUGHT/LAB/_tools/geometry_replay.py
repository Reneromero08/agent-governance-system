"""Compare only pinned geometry and spectrum functions on synthetic CPU samples."""
import ast
import math
import random

from _lib.env_paths import lab_root
from _lib.experiments import inputs
from _lib.numerics import geometry

PINS = {
    "EIGEN_HOLO/eigen_buddy/proofs/capstone.py":
        "3594b14ee78f005050461b2b366ed77426c411ebeb303900450d7ec02f8e8770",
    "EIGEN_HOLO/eigen_buddy/proofs/cybernetic_loop.py":
        "80c6dd0a03b532f192e151240350483026ce25227bea3d52723d9eed23c8b9df",
    "FORMULA/baselines/v2_2/q17_governance/verify_q17.py":
        "328868b2740034b53750c771e157a4d7226fdc7886061c86c025035d1de9d92d",
    "FORMULA/baselines/v2_2/q17_governance/verify_q17_harden.py":
        "e540bb5df27340f14141f4a80a89eb22a2ed80f4a33126b108d8f526cdc2c9ab",
    "FORMULA/baselines/v2_2/q17_governance/verify_q17_push.py":
        "3aa64b56dd944949ce5482d2d8161099c817a14329164a8c573626be5908eacf",
    "AGENTS/model_tests/kimi-K2.5/q51/phase_2_wrong_direction/tests/investigate_minilm_discrepancy.py":
        "132584b00ef6e20e918b5baf52876eafaf61b1278fb387dfd753cb371509d5ab",
    "FORMULA/baselines/v1/questions/critical_q50_1920/tests/test_q50_alignment_distortion.py":
        "1985405cf92b30c73b3f37c8217873873aeadd49034f5b871a0ebdaaccf9bfa0",
    "FORMULA/baselines/v1/questions/critical_q50_1920/tests/test_q50_alignment_spectrum.py":
        "1336280cd38747169c46296f21bb4832d2cfbe08dc48b7c77a72da24834ce016",
    "FORMULA/baselines/v1/questions/critical_q50_1920/tests/test_q50_cross_modal.py":
        "942002a7674d0008f56669fa374066b070615772da67878649ae514fc8611a67",
    "FORMULA/baselines/v1/questions/critical_q50_1920/tests/test_q50_first_principles.py":
        "834f2179d51bb00a0f225c6fd68d8acfbd02d50b9cf674123899a0c048572168",
    "FORMULA/baselines/v1/questions/critical_q50_1920/tests/test_q50_riemann_connection.py":
        "b6e37bf2231725ddc367d6d53aabefd1c667ebcf24f04fa655d38d0a125b55d8",
    "FORMULA/baselines/v1/questions/critical_q50_1920/tests/test_q50_training_dynamics.py":
        "5b595c8a2b63c3a2fe89cf84ee3cb23dec73440bdc98039c448c4ac4d0b38e6d",
    "FORMULA/baselines/v1/questions/medium_q20_1360/tests/test_q20_tautology_falsification.py":
        "4136d11326f80684fd2da992cf170e6d8381ad42350d91d170f38fe33d8b565f",
}


def _leaf(path, data, np, torch):
    name = ("gen_geometry" if path.endswith("/capstone.py") else
            "gen_transforms" if "/q17_governance/" in path or "/eigen_buddy/" in path else
            "get_eigenspectrum")
    node, = [n for n in ast.parse(data, filename=path).body
             if isinstance(n, ast.FunctionDef) and n.name == name]
    if node.decorator_list:
        raise ValueError("Expected a plain function")
    env = {"np": np, "torch": torch, "math": math, "random": random}
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), env)
    return name, env[name]


def _same(a, b):
    if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
        raise ValueError("Numerical parity failed")


def verify():
    import numpy as np
    import torch

    sources = inputs(lab_root(), PINS)
    counts = [0, 0]
    rng = np.random.default_rng(17)
    matrices = (rng.normal(size=(19, 5)), rng.normal(size=(3, 7)).astype("float32"),
                np.ones((6, 3)))
    saved = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            for path, data in sources.items():
                name, original = _leaf(path, data, np, torch)
                if name == "get_eigenspectrum":
                    for x in matrices:
                        _same(original(x), geometry.get_eigenspectrum(x))
                    counts[1] += 1
                    continue
                for seed, pts in ((42, 8), (17, 11)):
                    random.seed(seed)
                    torch.random.default_generator.manual_seed(seed)
                    features, labels = original(32, pts)
                    stream = random.Random(seed)
                    generator = torch.Generator(device="cpu").manual_seed(seed)
                    actual, classes = geometry.gen_transforms(32, pts, rng=stream, generator=generator)
                    _same(features.numpy(), actual.numpy())
                    _same(labels.numpy(), classes.numpy())
                    if (set(labels.tolist()) != {0, 1, 2, 3} or stream.getstate() != random.getstate()
                            or not generator.get_state().equal(torch.random.get_rng_state())):
                        raise ValueError("Incomplete class coverage or random stream drift")
                counts[0] += 1
    finally:
        random.setstate(saved)
    if counts != [5, 8]:
        raise ValueError("Incomplete geometry source coverage")
    return tuple(counts)


if __name__ == "__main__":
    transforms, spectra = verify()
    print(f"CPU parity | {transforms} transform generators and {spectra} covariance spectra")
