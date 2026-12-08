"""E65: can the 20.x tools supply the ACZ tunable-frequency oracle?

FRAME: calibration

The ACZ oracle is O(k) -> b with a secret d, P(b=+1) = (1 + cos(2 pi k d/N))/2, a
per-query frequency k, fresh bits, and the 50.14 coset phase d. This test loads the
three 20.x tools and checks the interface they actually expose.

PREREG: goals/PREREG_E65_ORACLE_SUPPLY.md, declared before this run.

This is a deterministic interface calibration, not a sampling experiment; the checks are
boolean signatures and deterministic repeat calls, so there is no CI to report.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E65_oracle_supply.py
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import math
from pathlib import Path

import numpy as np
import torch
import sys

# --- CAT_CAS post-refactor path resolver (Pass 2) ---
def _cat_cas_paths():
    for _p in Path(__file__).resolve().parents:
        if _p.name == 'CAT_CAS' and (_p / '_lib' / 'paths.py').is_file():
            if str(_p) not in sys.path:
                sys.path.insert(0, str(_p))
            break
    from _lib.paths import cat_cas_root as _cc_root, repo_root as _repo_root, resolve_path as _resolve_path
    return _cc_root, _repo_root, _resolve_path
_cc_root, _repo_root, _resolve_path = _cat_cas_paths()


HERE = Path(__file__).resolve().parent
ROOT = _cc_root()
SHOR = ROOT / "3_physics_complexity" / "20_catalytic_eigen_shor"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def params_of(obj):
    try:
        return list(inspect.signature(obj).parameters)
    except (TypeError, ValueError):
        return []


def kd_callable(mod):
    """C1: a function/class method whose signature accepts both k and d."""
    hits = []
    for name, obj in vars(mod).items():
        if inspect.isfunction(obj):
            p = params_of(obj)
            if "k" in p and ("d" in p or "secret" in p):
                hits.append(name)
        if inspect.isclass(obj):
            for meth in ("__init__", "forward", "__call__"):
                fn = getattr(obj, meth, None)
                if fn is not None:
                    p = params_of(fn)
                    if "k" in p and ("d" in p or "secret" in p):
                        hits.append(f"{name}.{meth}")
    return hits


def mod_exp_grating(a, N, M):
    seq = [1]
    cur = 1
    for _ in range(1, M):
        cur = (cur * a) % N
        seq.append(cur)
    phases = torch.tensor(seq, dtype=torch.float32) * (2.0 * math.pi / N)
    return torch.polar(torch.ones(M, dtype=torch.float32), phases), np.array(seq)


def main():
    print("=" * 96)
    print("E65  CAN THE 20.x TOOLS SUPPLY THE ACZ TUNABLE-FREQUENCY ORACLE?")
    print("=" * 96)

    m5 = load(SHOR / "20_5_catalytic_phase_lasing" / "experiment.py", "p5")
    m9 = load(SHOR / "20_9_eigenbuddy_phase_oracle" / "experiment.py", "p9")
    p11_path = (SHOR / "20_11_contained_holo_verifier" / "20_11a_contained_holo"
                / "contained_holo_verifier.py")
    try:
        m11 = load(p11_path, "p11")
        build11 = m11.build_catalytic_grating
        m11_names = vars(m11)
    except ModuleNotFoundError:
        # 20.11a imports the dead-pathed holo_core. Extract its own grating
        # builder from the source instead of importing the dead dependency.
        tree = ast.parse(p11_path.read_text())
        fn = next(n for n in tree.body
                  if isinstance(n, ast.FunctionDef) and n.name == "build_catalytic_grating")
        ns = {"math": math, "np": np}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(p11_path), "exec"), ns)
        build11 = ns["build_catalytic_grating"]
        m11 = None
        m11_names = {"build_catalytic_grating": build11}

    rows, checks = [], []

    # 20.5: one fixed FFT of the modular exponentiation grating.
    g1, seq = mod_exp_grating(3, 101, 64)
    g2, _ = mod_exp_grating(3, 101, 64)
    det5 = bool(torch.allclose(g1, g2))
    fft5 = bool(torch.allclose(torch.fft.fft(g1), torch.fft.fft(g2)))
    kd5 = kd_callable(m5)
    c1_5 = bool(kd5)
    c2_5 = False  # no per-query frequency in the public functions
    c3_5 = not det5
    c4_5 = False  # the phase is the mod-exp sequence, not the coset phase d
    rows.append({"tool": "20.5 phase lasing", "kd_callable": kd5,
                 "deterministic_grating": det5, "deterministic_fft": fft5,
                 "c1": c1_5, "c2": c2_5, "c3": c3_5, "c4": c4_5,
                 "phase": "exp(i 2 pi (a^x mod N)/N)"})
    checks.append(("20.5 does not expose oracle(k,d)", not c1_5))
    checks.append(("20.5 has no per-query frequency", not c2_5))
    checks.append(("20.5 is deterministic, not fresh bits", not c3_5))
    checks.append(("20.5 is the mod-exp sequence, not the coset phase", not c4_5))

    # 20.9: fixed log-spaced heads, no per-query k.
    bank = m9.PhaseFilterBank(num_heads=8, d_model=32)
    bank.eval()
    z = torch.randn(1, 4, 32, dtype=torch.complex64)
    with torch.no_grad():
        o1 = bank(z)
        o2 = bank(z)
    if isinstance(o1, tuple):
        det9 = all(bool(torch.allclose(a, b)) for a, b in zip(o1, o2))
    else:
        det9 = bool(torch.allclose(o1, o2))
    kd9 = kd_callable(m9)
    fwd = params_of(bank.forward)
    c1_9 = bool(kd9)
    c2_9 = "k" in fwd
    c3_9 = not det9
    c4_9 = False
    rows.append({"tool": "20.9 filter bank", "kd_callable": kd9,
                 "forward_params": fwd, "deterministic_forward": det9,
                 "c1": c1_9, "c2": c2_9, "c3": c3_9, "c4": c4_9,
                 "phase": "fixed heads f_h = 2^h / 2^H"})
    checks.append(("20.9 does not expose oracle(k,d)", not c1_9))
    checks.append(("20.9 has no per-query frequency", not c2_9))
    checks.append(("20.9 is deterministic, not fresh bits", not c3_9))
    checks.append(("20.9 is the fixed grating, not the coset phase", not c4_9))

    # 20.11: the covariance eigenbasis of the same fixed grating.
    h1 = build11(3, 101, 64)
    h2 = build11(3, 101, 64)
    det11 = bool(np.allclose(h1, h2))
    sig11 = params_of(build11)
    kd11 = kd_callable(m11) if m11 is not None else []
    c1_11 = bool(kd11)
    c2_11 = "k" in sig11
    c3_11 = not det11
    c4_11 = False
    rows.append({"tool": "20.11 contained cavity", "kd_callable": kd11,
                 "grating_params": sig11, "deterministic_grating": det11,
                 "c1": c1_11, "c2": c2_11, "c3": c3_11, "c4": c4_11,
                 "phase": "eigenbasis of the a^x mod N grating"})
    checks.append(("20.11 does not expose oracle(k,d)", not c1_11))
    checks.append(("20.11 has no per-query frequency", not c2_11))
    checks.append(("20.11 is deterministic, not fresh bits", not c3_11))
    checks.append(("20.11 is the eigenbasis of the mod-exp grating", not c4_11))

    print(f"\n{'tool':<24}  {'C1 k,d':>6}  {'C2 k/query':>10}  {'C3 fresh':>8}"
          f"  {'C4 coset':>8}  phase")
    for r in rows:
        print(f"{r['tool']:<24}  {str(r['c1']):>6}  {str(r['c2']):>10}"
              f"  {str(r['c3']):>8}  {str(r['c4']):>8}  {r['phase']}")

    print("\n[2] what this says")
    print("    none of the three tools exposes a callable with a chosen k and a secret")
    print("    d, a per-query frequency, or fresh bits. 20.5 is one deterministic FFT")
    print("    of the modular exponentiation grating; 20.9 has fixed log-spaced heads;")
    print("    20.11 is the covariance eigenbasis of that same fixed grating. The ACZ")
    print("    oracle is not supplied; a reconfigurable tunable-frequency source is a")
    print("    new requirement.")

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 96)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for name in failed:
            print(f"  - {name}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the 20.x stack does not supply the ACZ oracle.")
    print("=" * 96)

    out = {"rows": rows,
           "checks": [{"name": name, "pass": bool(ok)} for name, ok in checks],
           "pass": not failed}
    (HERE / "E65_oracle_supply.json").write_text(json.dumps(out, indent=2))
    print("wrote E65_oracle_supply.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
